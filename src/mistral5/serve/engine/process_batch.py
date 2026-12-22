"""A batched run: several requests decoded together in the engine's slots."""
from __future__ import annotations

import queue
import time

from serve.api.logprobs import parse_line as logprob_line, token as logprob_token
from serve.engine.errors import EngineDied
from serve.engine.process_control import DeadlinePassed, ProgressDeadline, ProgressPump, _NO_LINE
from serve.prompt import PromptText, room_error


SLOT_MARGIN = 8       # tokens the engine keeps free in a slot's context beyond prompt and answer


class EngineBatch:
    """ProcessEngine's batched generation."""

    def generate_batched(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stop_soon=None,
                         pin_session=False, stamps=None):
        """--batch: run solo (GEN) while alone, move to a batch slot (BGEN) when others arrive, and return to solo
        when left alone. Prompt reads and admissions take the control lines one at a time; a long read may give way
        to a much shorter waiting one (BYIELD). An early-leaving consumer is STOPped/BSTOPped and drained. The prompt
        goes to the engine once, as a text it tokenizes or as ids, and every run of the request names it by handle."""
        if not self.alive():
            raise EngineDied("the engine is unavailable; this request was not sent")
        self.progress = None
        self._reset_read()
        self._reset_windows()
        handle, n = self._hold_prompt(ids, embeddings)
        held = {"handle": handle, "gen": self.gen}      # the prompt on this engine process (a restart loses it)
        try:
            if isinstance(ids, PromptText):     # counted: an over-long prompt is refused here, before the stream starts
                max_new = ids.settle(n, int(max_new), self.max_context)
                yield None
            yield from self._generate_batched(ids, held, n, max_new, sampling, cancel, embeddings, session, stop_soon,
                                              pin_session=pin_session, stamps=stamps)
        finally:
            if held["gen"] == self.gen and self.alive():
                try:
                    self._send(f"PFREE {held['handle']}")       # the engine drops the held prompt
                except EngineDied:
                    pass

    def _generate_batched(self, ids, held, n, max_new, sampling, cancel, embeddings, session, stop_soon,
                          pin_session=False, stamps=None):
        keys = self.sampling_keys(sampling or {})
        if isinstance(ids, PromptText) and ids.clip:
            keys += " clip=1"
        out: list[int] = []
        pending: list[int] = []
        cap_limit = left = int(max_new)
        eff_prompt: int | None = None
        eff_cap_seen = False
        resume_synced = False
        extra: list[int] = []         # the tokens an earlier run of this request generated: the held prompt, then these
        meet, epoch = [], []          # per slot: the tokens of the prompt it covers, and the slot's epoch when it said so
        turns = set()                 # a match of the latest turn belongs to this prompt and epoch only
        handle = held["handle"]

        def attach(match: bool = True) -> None:       # the control lines are held: the prompt on this engine, and what its slots cover of it
            nonlocal handle, meet, epoch, turns
            if held["gen"] != self.gen:             # the engine restarted while this request waited: hold it again
                handle, _ = self._hold_prompt(ids, embeddings)
                held.update(handle=handle, gen=self.gen)
                meet, epoch, turns = [], [], set()
            if match and (not meet or epoch != self.slot_epoch):
                snap = list(self.slot_epoch)
                meet, turns = self._meet(handle, self.gen)
                epoch = snap

        def gen_keys() -> str:      # a run that continues after tokens were generated tells the grammar where the prompt ends
            return keys + (f" gprompt={n}" if out and " grammar=" in keys and " gprompt=" not in keys else "")

        def can_yield() -> bool:
            return not embeddings or self.info.get("prefill_yield_media") == 1

        def size() -> int:
            return n + len(extra)

        def ref() -> str:           # where a GEN line has its ids
            return f"#{handle}" + ("+" + ",".join(str(int(t)) for t in extra) if extra else "")

        def meets() -> list[int]:   # what each slot still covers of the prompt: nothing once the slot changed
            return [m if e == self.slot_epoch[b] else 0 for b, (m, e) in enumerate(zip(meet, epoch))]

        def note(slot: int) -> None:     # the slot now holds a start of the prompt: its own run's tokens
            meet[slot], epoch[slot] = self.slot_held[slot], self.slot_epoch[slot]

        def sync_resume(base_out: int) -> None:
            nonlocal cap_limit, eff_prompt, eff_cap_seen, resume_synced
            if resume_synced:
                return
            pp = self.prompt_progress()
            if not pp.get("cap") and not pp.get("prompt"):
                return
            resume_synced = True
            if pp.get("prompt"):
                eff_prompt = max(1, int(pp["prompt"]) - base_out)
            if pp.get("cap"):
                cap_limit = min(cap_limit, base_out + int(pp["cap"]))
                eff_cap_seen = True
            self._set_resume_effective(eff_prompt, cap_limit if eff_cap_seen else None)
            stamp_eff()

        def stamp_eff() -> None:
            if isinstance(self.last, dict) and self.last is not last0:
                if eff_cap_seen:
                    self.last["effective_cap"] = cap_limit
                if eff_prompt is not None:
                    self.last["effective_prompt"] = eff_prompt
        ok = yield from self._take_control(cancel, size())
        if not ok:
            return
        holding, born = True, self.gen                  # born: engine generation holding the control lines
        slot, slot_gen, gen0, reserved, reserved_gen = None, None, None, None, None
        solo_slot, run0, admit0, run_size, ctl_epoch = None, 0, 0, 0, 0
        phase = "none"            # solo -> admit -> slot; "none" once the engine is done with it
        stop_sent = False
        place = self.admission.arrive()   # this request's place in the line for KV room
        yields, solo_again = 0, 0
        carry = [0, 0, 0]         # draft counts (accepted, offered) and windows of the runs before the current one
        first, last0 = [], self.last   # reused prefix of the first run; `last` before this request's first DONE
        self.read_ms = 0.0             # the prompt-read time of every run this request makes
        self.net_read = None           # ... and the time and tokens of the runs that report a net read
        try:
            attach()
            while True:   # loops when a request alone in a slot returns to solo
                if not holding:
                    ok = yield from self._take_control(cancel, size())
                    if not ok:
                        return
                    holding, born = True, self.gen
                    attach()
                solo_slot = None
                with self.slot_cv:
                    # With slot 0 as the solo session, a solo run on another slot's state is only possible when the
                    # engine runs it there (solo_any_slot); else every conversation stays in its own slot (a solo run
                    # would copy its conversation into slot 0 over the one that slot holds) and a lone request is a
                    # batch of one.
                    any_slot = bool(self.info.get("solo_any_slot"))
                    # a continuous engine runs every request in a slot (a lone one's window is the solo window)
                    alone = not any(self.slot_busy) and self.waiting == 0 and (any_slot or not self.info.get("slot0_solo")) \
                        and not self.info.get("continuous")
                    if alone and left > 1 and any_slot:
                        solo_meets = meets()
                        solo_slot = self.pick_slot(solo_meets, size(), session, pin_session, turns,
                                                   self.slot_hint(stamps))
                        if solo_slot is None:
                            alone = False
                        else:
                            self.note_slot_choice(solo_slot, solo_meets, size(), session, turns)
                            self.slot_busy[solo_slot] = True
                            self.claim_slot(solo_slot, session)
                            reserved, reserved_gen = solo_slot, self.gen
                if alone and left > 1:
                    if solo_slot is not None:
                        head = f"SGENI {solo_slot} {left}{gen_keys()} {embeddings}" if embeddings else \
                            f"SGEN {solo_slot} {left}{gen_keys()}"
                    else:
                        head = f"GENI {left}{gen_keys()} {embeddings}" if embeddings else f"GEN {left}{gen_keys()}"
                    self._reset_read()
                    resume_synced = False
                    self._send(f"{head} {ref()}")
                    if stamps is not None:                  # a solo run reads the prompt at once
                        stamps.setdefault("admitted", time.time())
                    run0, run_size, yield_sent = len(out), size(), False
                    if solo_slot is not None:
                        self._hold(solo_slot, 0)                # the run overwrites what the slot held
                    phase = "solo"
                    self._ctl_mode, self._ctl_result, self._yielded = "solo", None, None
                    self._ctl_erred = False
                    def others():       # a request waiting moves this one into a slot, if one can ever hold it
                        with self.slot_cv:
                            return self.waiting > 0
                    for x in self._control(cancel, pending.append, stop_when=others, stop_soon=stop_soon,
                                           prompt_len=size()):
                        if pending:
                            sync_resume(run0)
                        while pending:
                            t = pending.pop(0)
                            out.append(t)
                            yield t
                        if x is None:                       # heartbeat
                            if (not yield_sent and not out and can_yield() and yields < self.YIELDS_MAX and
                                    self._shorter_waiting(size(), 2 if solo_slot is None else 1)):
                                if solo_slot is None:
                                    with self.slot_cv:      # slot the partial read will wait in
                                        yield_meets = meets()
                                        reserved = self.pick_slot(yield_meets, size(), session, pin_session, turns)
                                        if reserved is not None:
                                            self.note_slot_choice(reserved, yield_meets, size(), session, turns)
                                            self.slot_busy[reserved] = True
                                            self.claim_slot(reserved, session)
                                            reserved_gen = self.gen
                                if reserved is not None:    # (a solo run in a slot parks its read in that slot)
                                    self._send(f"BYIELD {reserved}")
                                    yield_sent = True
                            yield None
                    phase = "none"                          # DONE was read
                    if self._yielded is None:
                        sync_resume(run0)
                    self._note_first_reused(first, last0)
                    while pending:
                        t = pending.pop(0)
                        out.append(t)
                        yield t
                    if self._yielded is not None and reserved is not None and self._yielded[0] == reserved:
                        slot, slot_gen, reserved, reserved_gen = reserved, reserved_gen, None, None
                    elif reserved is not None:              # did not give way: release the slot
                        if self.gen == reserved_gen:
                            self._solo_kept(solo_slot, run_size, out[run0:], cancelled=cancel.is_set())
                            if solo_slot is not None:
                                note(solo_slot)
                                self.stamp_slot(stamps, solo_slot)
                            with self.slot_cv:
                                self.slot_busy[reserved] = False
                                self.slot_cv.notify_all()
                        reserved, reserved_gen = None, None
                    if slot is None:
                        finish = (self.last or {}).get("finish") if isinstance(self.last, dict) else None
                        left = cap_limit - len(out)
                        soft = stop_soon is not None and stop_soon.is_set()
                        if cancel.is_set() or soft or left <= 0 or finish in ("stop", "length", "error") or (out and out[-1] in self.eos_ids()):
                            self._carry_run(carry, first, last0, True)
                            stamp_eff()
                            return
                        self._carry_run(carry, first, last0, False)
                        extra = list(out)                   # continues in a batch slot
                ticket = None
                try:
                    while True:
                        if slot is None:
                            # prefer the slot holding this prompt's start, else the longest unused
                            refresh = False
                            with self.slot_cv:
                                while True:
                                    if any(not self.slot_busy[b] and self.slot_held[b] > 0
                                           and (b >= len(epoch) or epoch[b] != self.slot_epoch[b])
                                           for b in self.slot_order):
                                        refresh = True
                                        break
                                    # a request not yet entitled to ask for room holds no place in the slot line
                                    if self.admission.room_may_ask(place, self.slot_ends, not any(self.slot_busy)):
                                        if ticket is None:
                                            ticket = self.admission.join(session if pin_session else None)
                                    elif ticket is not None:
                                        self.admission.leave(ticket)
                                        ticket = None
                                    cur_meets = meets()
                                    slot = self.pick_slot(cur_meets, size(), session, pin_session, turns,
                                                          self.slot_hint(stamps))
                                    if ticket is not None and slot is not None:
                                        busy_sessions = {self.slot_owner[b] for b in self.slot_order
                                                         if self.slot_busy[b] and b in self.slot_owner}
                                        if self.admission.may_go(ticket, busy_sessions):
                                            self.note_slot_choice(slot, cur_meets, size(), session, turns)
                                            self.slot_busy[slot] = True
                                            self.claim_slot(slot, session)
                                            slot_gen = self.gen
                                            self.admission.leave(ticket)
                                            ticket = None
                                            self.slot_cv.notify_all()
                                            break
                                    slot = None
                                    if holding:
                                        # never wait for a slot holding the control lines: a read that gave way
                                        # waits in its slot for them, and only its end frees that slot
                                        self.admitting = max(0, getattr(self, "admitting", 0) - 1)
                                        self.ctl.release()
                                        holding = False
                                        self.slot_cv.notify_all()
                                    self.slot_cv.wait(timeout=10.0)
                                    if cancel.is_set():
                                        return
                            if refresh:
                                if not holding:
                                    ok = yield from self._take_control(cancel, size())
                                    if not ok:
                                        return
                                    holding, born = True, self.gen
                                attach()
                                continue
                        if not holding:                         # waited for the slot: take the control lines again
                            ok = yield from self._take_control(cancel, size())
                            if not ok:
                                return
                            holding, born = True, self.gen
                            attach(match=slot_gen != born)
                            if slot_gen != born:                # engine restarted while waiting: re-pick on new gen
                                slot, slot_gen = None, None
                                self._yielded = None
                                continue
                        if self._yielded is not None:           # gave way: waiting requests go first
                            self._hold(slot, self._yielded[1])
                            note(slot)
                            self._yielded = None
                            yields += 1
                            self._release_control()
                            holding = False
                            with self.slot_cv:
                                ctl_epoch = self.ctl_epoch
                            ok = yield from self._take_control(cancel, size(), after_epoch=ctl_epoch)
                            if not ok:
                                return
                            holding, born = True, self.gen
                            attach(match=slot_gen != born)
                            if slot_gen != born:                # engine restarted while waiting: re-pick on new gen
                                slot, slot_gen = None, None
                                continue
                        slot_ctx = int((self.info or {}).get("slot_context") or 0) or self.max_context
                        room = slot_ctx - size() - SLOT_MARGIN
                        left = cap_limit - len(out)
                        if left < 1 or room < 1:
                            if out or left < 1:
                                self._carry_run(carry, first, last0, True)
                                stamp_eff()
                                return
                            raise room_error(size(), slot_ctx)
                        left = min(left, room)                  # the slot's room
                        while not self.slot_q[slot].empty():
                            self.slot_q[slot].get_nowait()
                        with self.slot_cv:              # another request waits to be admitted: the engine waits for it
                            more = " more=1" if self.waiting > 0 else ""   # before its next round (BGEN more=1)
                        head = (f"BGENI {slot} {left}{gen_keys()}{more} {embeddings}" if embeddings
                                else f"BGEN {slot} {left}{gen_keys()}{more}")
                        self._reset_read()
                        resume_synced = False
                        admit0 = len(out)
                        self._send(f"{head} {ref()}")
                        # admitted from here, unless the KV pool sends it back to wait (below)
                        stamped = stamps is not None and "admitted" not in stamps
                        if stamped:
                            stamps["admitted"] = time.time()
                        self._hold(slot, 0)                     # admission overwrites the slot
                        phase = "admit"
                        self._ctl_mode, self._ctl_result, self._yielded = "batch", None, None
                        self._ctl_erred = False
                        asked = False

                        def ask_yield():    # a shorter request waits: the read gives way at its next chunk boundary
                            nonlocal asked
                            if (not asked and can_yield() and yields < self.YIELDS_MAX and
                                    self._shorter_waiting(size())):
                                self._send(f"BYIELD {slot}")
                                asked = True
                        for x in self._control(cancel, pending.append, idle=ask_yield, prompt_len=size()):
                            if pending:
                                sync_resume(admit0)
                            while pending:
                                t = pending.pop(0)
                                out.append(t)
                                yield t
                            if x is None:
                                ask_yield()
                                yield None
                        if self._ctl_result and self._ctl_result[0] == "wait":
                            # no KV room for it now: the slot goes back and the request asks again once a slot ends
                            self._reset_read()
                            phase = "none"
                            if stamped:                         # it waits again: not admitted yet
                                stamps.pop("admitted", None)
                            with self.slot_cv:
                                ends = self.slot_ends
                                self.admission.room_refused(place, ends)
                                self.slot_busy[slot] = False
                                self.slot_cv.notify_all()
                            slot, slot_gen = None, None
                            self._release_control()
                            holding = False
                            beat = time.monotonic()
                            while not cancel.is_set():
                                with self.slot_cv:
                                    if self.admission.room_may_ask(place, self.slot_ends, not any(self.slot_busy)):
                                        break
                                    self.slot_cv.wait(timeout=1.0)
                                if time.monotonic() - beat >= 10.0:
                                    beat = time.monotonic()
                                    yield None
                            if cancel.is_set():
                                return
                            if held["gen"] == self.gen:
                                # the engine holds a bounded number of prompts and newer requests' may have pushed this
                                # one out while it waited: it is held again before the request asks again
                                self._send(f"PFREE {handle}")
                                handle, _ = self._hold_prompt(ids, embeddings)
                                held["handle"] = handle
                            continue
                        cont = bool(self._ctl_result and self._ctl_result[1])
                        yielded_here = (not cont and self._yielded is not None and self._yielded[0] == slot
                                        and not cancel.is_set())
                        if not yielded_here:
                            sync_resume(admit0)
                        self._note_first_reused(first, last0)
                        phase = "slot" if cont else "none"
                        while pending:
                            t = pending.pop(0)
                            out.append(t)
                            yield t
                        if yielded_here:
                            continue                            # gave way: retry after the shorter request
                        if not cont and self._yielded is not None and self._yielded[0] == slot:
                            self._yielded = None                # gave way, then cancelled: not the next admission's
                        break
                finally:
                    with self.slot_cv:
                        if ticket is not None:
                            self.admission.leave(ticket)
                        self.admission.room_leave(place)
                        self.slot_cv.notify_all()
                self._release_control()
                holding = False
                if not cont:
                    self._carry_run(carry, first, last0, True)
                    stamp_eff()
                    return
                notok = bool(self._ctl_result and len(self._ctl_result) > 2 and self._ctl_result[2])
                gen0 = len(out) if notok else len(out) - 1  # the admission's token, if any; the slot feeds it first
                going_solo = False
                slot_lp: list = []                       # BP lines waiting for their BT line
                proc, q = self.proc, self.slot_q[slot]
                clock = ProgressDeadline(self.silence_s)
                pump = ProgressPump(q, clock, lambda: getattr(self, "batch_progress", 0.0))
                beat = time.monotonic()
                while True:
                    if not stop_sent and not going_solo and stop_soon is not None and stop_soon.is_set():
                        self._send(f"BSTOP {slot}")             # the windows under way still come, then BDONE
                        stop_sent = True
                    try:
                        line = pump.next()
                    except DeadlinePassed:
                        phase = "none"
                        raise self._batch_timeout(proc, f"the engine stopped answering batch slot {slot}")
                    if line is _NO_LINE:               # no line within the wait: heartbeat/cancel only
                        if cancel.is_set() and not stop_sent:
                            self._send(f"BSTOP {slot}")
                            stop_sent = True
                        if time.monotonic() - beat >= 10.0:
                            beat = time.monotonic()
                            yield None
                        continue
                    beat = time.monotonic()
                    pump.note_line()
                    if line is None:
                        phase = "none"
                        raise self._died()
                    if line.startswith("BP "):                  # a kept pick's logprobs, ahead of its BT line
                        slot_lp.append(logprob_line(line.split()[2:]))
                        continue
                    if line.startswith("BT "):
                        f = line.split()
                        tokens = f[2:]
                        clock.window(len(tokens))           # a window with tokens: genuine progress
                        self._count_window(len(tokens))
                        lps, slot_lp[:] = list(slot_lp), []
                        for k, t in enumerate(int(x) for x in tokens):   # a window's tokens for this slot, in order
                            t = logprob_token(t, lps[k] if k < len(lps) else None)
                            out.append(t)
                            if cancel.is_set():
                                if not stop_sent:
                                    self._send(f"BSTOP {slot}")
                                    stop_sent = True
                                continue
                            yield t
                        if not going_solo and not stop_sent and not cancel.is_set() and \
                                self._may_go_solo(cap_limit - len(out), solo_again, embeddings):
                            self._send(f"BSTOP {slot}")         # alone now: continue solo
                            going_solo = True
                    elif line.startswith("BDONE "):
                        phase = "none"
                        f = line.split()
                        self._note_bdone(slot, f)
                        self._bdone_last(f)
                        # the slot holds the prompt and every token fed (all but the last)
                        self._hold(slot, size() + len(out) - gen0 - 1 if len(out) > gen0 else 0,
                                   cancelled=cancel.is_set())
                        note(slot)
                        self.stamp_slot(stamps, slot)       # this request's next pass looks for its conversation here
                        again = (going_solo and f[3:4] == ["cancel"] and not cancel.is_set() and len(out) < cap_limit
                                 and not (out and out[-1] in self.eos_ids())
                                 and not (stop_soon is not None and stop_soon.is_set()))
                        self._carry_run(carry, first, last0, not again)
                        if not again:
                            stamp_eff()
                        if again:
                            # continue on the solo path
                            if self.gen == slot_gen:
                                self.slot_used[slot] = time.time()
                                with self.slot_cv:
                                    self.slot_busy[slot] = False
                                    self.slot_cv.notify_all()
                            slot, slot_gen, gen0 = None, None, None
                            extra, left = list(out), cap_limit - len(out)
                            solo_again += 1
                            break
                        return
        finally:
            # consumer left early or errored: keep engine and server in step
            try:
                if phase in ("solo", "admit") and (self.gen != born or not self.alive()):
                    phase = "none"                      # engine gone: nothing to drain
                if phase in ("solo", "admit") and self._ctl_erred:
                    phase = "none"                      # it ended on the engine's ERR: no DONE to wait for
                drained = phase in ("solo", "admit")    # this run's DONE is read below
                admit_line = None
                if phase == "solo":
                    self._send("STOP")
                    self._drain_control("DONE", born=born)
                elif phase == "admit":
                    self._send("STOP")
                    admit_line = self._drain_control(("BADM", "BWAIT"), born=born)
                    if admit_line and admit_line.startswith("BADM ") and admit_line.split()[2:3] in (["1"], ["2"]):
                        sync_resume(admit0)
                        phase = "slot"
                if drained and phase != "slot":
                    waited = bool(admit_line and admit_line.startswith("BWAIT")) or bool(
                        self._ctl_result and self._ctl_result[0] == "wait"
                    )
                    if not waited and self._yielded is None:
                        sync_resume(run0 if phase == "solo" else admit0)
                    self._carry_run(carry, first, last0, True)     # a request that ran in earlier runs too
                    stamp_eff()
            except EngineDied:
                pass
            if holding:
                self._release_control()
            if reserved is not None and self.gen == reserved_gen:
                if reserved == solo_slot:
                    self._solo_kept(solo_slot, run_size, out[run0:], cancelled=cancel.is_set())
                with self.slot_cv:
                    self.slot_busy[reserved] = False
                    self.slot_cv.notify_all()
            if slot is not None and self.gen == slot_gen:
                self.slot_used[slot] = time.time()
                if phase == "slot":
                    self._hold(slot, 0)
                    f = self._release_slot_when_done(slot, size(), wait_s=self.BDONE_WAIT_S, cancel=cancel,
                                                     born=slot_gen)
                    if f is not None:
                        self._bdone_last(f)
                        self._carry_run(carry, first, last0, True)
                        stamp_eff()
                    elif isinstance(self.last, dict):
                        # the BDONE is still to come: the counts of the DONE before it are not this request's
                        for k in ("drafts_accepted", "drafts_offered", "windows"):
                            self.last.pop(k, None)
                        carry[:] = [0, 0, 0]
                else:
                    with self.slot_cv:
                        self.slot_busy[slot] = False
                        self.slot_cv.notify_all()
