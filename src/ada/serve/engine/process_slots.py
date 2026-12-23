"""The engine's slots: releasing one when its request is done, the batch's bookkeeping, holds, and picking a slot."""
from __future__ import annotations

import queue
import threading
import time

from serve.engine.errors import EngineDied, EngineError
from serve.prompt import PromptText
from serve.engine.process_lines import request_err


# A prompt that shares at least this many tokens with an idle slot's conversation (up to a checkpoint, as a common
# system prompt) goes to that slot rather than an empty one, though it does not continue all the slot holds.
SHARED_HEAD_MIN = 1024


class EngineSlots:
    """ProcessEngine's slot bookkeeping around a batched run."""

    def _release_slot_when_done(self, slot: int, prompt_size: int | None = None, wait_s: float = 0.0, cancel=None,
                                born: int | None = None):
        """BSTOP a slot whose consumer left and free it at BDONE. Waits up to `wait_s` (or, while `cancel` is unset, until the
        slot finishes or `cancel` fires) and returns its fields (None when it has not come: the rest is freed in the
        background)."""
        with self.slot_cv:
            if getattr(self, "starting", False) or (born is not None and self.gen != born) or slot >= len(self.slot_q):
                return None
            slots = self.slot_q
            target = (self.proc, self._wlock())
        try:
            self._send(f"BSTOP {slot}", target=target)
        except EngineDied:
            pass
        proc, q = target[0], slots[slot]
        silence = float(self.silence_s or 0)
        heard = time.monotonic()

        def drain(end, stop_ev=None):   # "done" (fields) | "gone" (engine ended) | "wait" (not yet)
            nonlocal heard
            while time.monotonic() < end:
                if self.slot_q is not slots or getattr(self, "starting", False):
                    return "gone", None
                if stop_ev is not None and stop_ev.is_set():
                    return "wait", None
                step = 0.2 if stop_ev is not None else 5.0
                wait = min(step, end - time.monotonic())
                if silence:
                    wait = min(wait, heard + silence - time.monotonic())
                try:
                    line = q.get(timeout=max(0.0, wait))
                except queue.Empty:
                    if silence and time.monotonic() >= heard + silence:
                        self._batch_timeout(proc, f"the engine stopped answering BSTOP for slot {slot}")
                        return "gone", None
                    if stop_ev is not None and not self.alive():
                        return "gone", None
                    continue
                if line is None:
                    return "gone", None
                heard = time.monotonic()
                if line.startswith("BDONE "):
                    f = line.split()
                    return "done", f
            return "wait", None

        def free(fields):
            with self.slot_cv:
                if self.slot_q is not slots or getattr(self, "starting", False):
                    return None
                if fields is not None:
                    self._note_bdone(slot, fields)
                cancelled = bool(cancel is not None and cancel.is_set())
                # BDONE counts the whole slot run even when the consumer closed partway through a BT line.
                generated = int(fields[2]) if fields and len(fields) > 2 and fields[2].isdigit() else 0
                self._hold(slot, prompt_size + generated - 1 if prompt_size is not None and generated else 0,
                           cancelled=cancelled)
                self.slot_busy[slot] = False
                self.slot_cv.notify_all()
                return fields

        if cancel is not None and not cancel.is_set():
            state, fields = drain(float("inf"), stop_ev=cancel)
        else:
            state, fields = drain(time.monotonic() + wait_s) if wait_s > 0 else ("wait", None)
        if state != "wait":
            return free(fields)

        def wait():
            _, fields = drain(float("inf"))
            free(fields)
        threading.Thread(target=wait, daemon=True).start()
        return None

    def _note_bdone(self, slot: int, f: list[str]):
        """Keep a slot's draft counts from its BDONE line (optional trailing accepted, offered; None when absent)."""
        known = len(f) >= 7 and f[5].isdigit() and f[6].isdigit()
        counts = (int(f[5]) if known else None, int(f[6]) if known else None, time.time())
        lock = getattr(self, "_slot_drafts_lock", None)
        if lock is not None:
            with lock:
                self.slot_drafts[slot] = counts
        else:
            self.slot_drafts[slot] = counts

    def _bdone_last(self, f: list[str]):
        """This thread's `last` after a BDONE: finish, decode ms and the request's own draft counts and windows
        (optional trailing accepted, offered, windows; without them they are unknown, never an earlier run's)."""
        if len(f) < 5 or not isinstance(self.last, dict):
            return
        prev = {k: v for k, v in self.last.items() if k not in ("drafts_accepted", "drafts_offered", "windows", "hits", "lookups", "offloaded", "file_reads", "waits")}
        counts = {"drafts_accepted": int(f[5]), "drafts_offered": int(f[6])} \
            if len(f) >= 7 and f[5].isdigit() and f[6].isdigit() else {}
        if len(f) >= 8 and f[7].isdigit():
            counts["windows"] = int(f[7])
        if len(f) >= 11 and all(x.isdigit() for x in f[8:11]):   # the request's expert lookups (none counted: all zero)
            counts.update(hits=int(f[8]), lookups=int(f[9]), offloaded=int(f[10]))
            if len(f) >= 12 and f[11].isdigit():                  # the lookups whose expert came off the SSD
                counts.update(file_reads=int(f[11]))
        if len(f) >= 13:
            try:
                pend_ms = float(f[12])
            except ValueError:
                pend_ms = 0.0
            if pend_ms > 0:
                self.read_ms = getattr(self, "read_ms", 0.0) + pend_ms
        if len(f) >= 17:                                         # what the decode windows waited for, in ms
            counts["waits"] = [float(x) for x in f[13:17]]
        self.last = {**prev, **counts, "finish": f[3], "decode_ms": float(f[4]),
                     "generated": int(f[2]) if f[2].isdigit() else self.last.get("generated")}

    def _carry_drafts(self, carry: list[int], final: bool):
        """Draft counts and windows of a request that ran in several engine runs (solo, then a slot, ...): the run
        just read adds to `carry`; at the request's last run `carry` joins its counts."""
        last = self.last
        if not isinstance(last, dict):
            last = {}
        drafts = last.get("drafts_offered") is not None and last.get("drafts_accepted") is not None
        windows = last.get("windows") is not None
        if final:
            if drafts:
                last["drafts_accepted"] += carry[0]
                last["drafts_offered"] += carry[1]
            if windows:
                last["windows"] += carry[2]
            carry[:] = [0, 0, 0]
        else:
            if drafts:
                carry[0] += last["drafts_accepted"]
                carry[1] += last["drafts_offered"]
            if windows:
                carry[2] += last["windows"]

    def _note_live(self, line: str):
        """A `PL <position> <total> <ms> <tok/s>` line: the display's position and speed inside a chunk."""
        f = line.split()
        if len(f) >= 5 and f[1].isdigit() and f[2].isdigit():
            self._note_read(f)
            try:
                self.prefill_tok_s_mean = float(f[4])
            except ValueError:
                pass

    def _note_first_reused(self, first: list, last0):
        """Keep the reused-prefix count of the request's first engine run: later runs of the same request (solo, then
        a slot; a read that gave way) find its own prompt and tokens in the slot, which is not an earlier cache."""
        last = self.last
        if not first and isinstance(last, dict) and last is not last0 and last.get("reused") is not None:
            first.append(last["reused"])

    def _carry_run(self, carry: list[int], first: list, last0, final: bool):
        """After an engine run: carry the draft counts and, at the request's last run, report the first run's reuse
        and the prompt-read time of all its runs (a later run only re-reads the token the slot lacks)."""
        self._note_first_reused(first, last0)
        last = self.last
        if final and isinstance(last, dict) and last is not last0:
            if first:
                last["reused"] = first[0]
            if self.read_ms > 0:
                # the read count of the whole request belongs beside the read time of all its runs, else a later run
                # that re-reads almost nothing reports a stamp-sized prompt_ms for the whole prompt
                last["prompt_ms"] = self.read_ms
            if self.net_read is not None:
                last["read_ms"], last["read_n"] = self.net_read
            first.clear()
        self._carry_drafts(carry, final)

    BDONE_WAIT_S = 2.0   # a leaving consumer waits this long for its slot's BDONE (the request's draft counts)

    YIELDS_MAX = 2   # times one prompt read may give way to a shorter waiting one

    def _take_control(self, cancel, plen: int, after_epoch: int | None = None):
        """Wait for the control lines, yielding None heartbeats; False when cancelled. `after_epoch`: this read gave
        way. Requests under half its length pass it; longer ones wait for it, so long reads do not take turns."""
        entry = [plen, int(after_epoch is not None)]

        def shorter() -> bool:      # a much shorter request waits (slot_cv held)
            return any(e is not entry and e[0] * 2 <= plen for e in self.wait_lens)

        def gave_way() -> bool:     # a read this request may not pass waits (slot_cv held)
            return not entry[1] and any(e[1] and e[0] < plen * 2 for e in self.wait_lens)
        with self.slot_cv:
            self.waiting += 1
            self.wait_lens.append(entry)
        beat = time.monotonic()
        acquired = False
        try:
            while True:
                if not self.alive() and not getattr(self, "starting", False):
                    # engine gone and not restarting: end now rather than wait for lines nobody will answer
                    raise EngineDied("the engine stopped while this request waited; it was not sent")
                with self.slot_cv:
                    turn = after_epoch is None or self.ctl_epoch > after_epoch or not shorter()
                if turn and self.ctl.acquire(timeout=0.5):
                    # a much shorter waiting request goes first: a decoder asking again is not held behind long reads
                    with self.slot_cv:
                        behind = shorter() or gave_way()
                    if self.alive() and not behind:
                        acquired = True
                        break
                    self.ctl.release()                  # died or restarting while acquiring, or another goes first
                    turn = False
                if not turn:
                    with self.slot_cv:
                        self.slot_cv.wait(timeout=0.5)
                if cancel.is_set():
                    return False
                if time.monotonic() - beat >= 10.0:     # heartbeat every 10 s
                    beat = time.monotonic()
                    yield None
        finally:
            with self.slot_cv:
                self.waiting = max(0, self.waiting - 1)
                if entry in self.wait_lens:
                    self.wait_lens.remove(entry)
                if acquired:
                    self.admitting = getattr(self, "admitting", 0) + 1
                    self.ctl_epoch += 1
                    self.slot_cv.notify_all()
        return True

    def _release_control(self):
        with self.slot_cv:
            self.admitting = max(0, getattr(self, "admitting", 0) - 1)
            self.slot_cv.notify_all()
        self.ctl.release()

    SOLO_AGAIN_MAX = 2      # times a request alone in a slot returns to the solo path
    SOLO_AGAIN_MIN_LEFT = 32  # ... and only with this many tokens still allowed

    def _may_go_solo(self, left: int, times: int, embeddings) -> bool:
        """Whether a request alone in a slot should go back to the solo path (needs INFO slot_cache=1; never on a
        continuous engine, whose lone slot runs the solo window where it is)."""
        if (embeddings or times >= self.SOLO_AGAIN_MAX or left < self.SOLO_AGAIN_MIN_LEFT or
                not (self.info or {}).get("slot_cache") or (self.info or {}).get("continuous") or
                ((self.info or {}).get("slot0_solo") and not (self.info or {}).get("solo_any_slot"))):
            return False
        with self.slot_cv:
            return (sum(1 for b in self.slot_busy if b) == 1 and self.waiting == 0
                    and getattr(self, "admitting", 0) == 0 and len(self.admission) == 0
                    and not getattr(self.admission, "room", None))

    def _shorter_waiting(self, plen: int, free: int = 1) -> bool:
        """A waiting prompt under half this length is worth giving way to, when `free` slots are free (the one it
        will run in, and the one the read waits in if it holds none yet)."""
        with self.slot_cv:
            return (sum(1 for b in self.slot_busy if not b) >= free and
                    any(e[0] * 2 <= plen for e in self.wait_lens))

    def _hold(self, slot: int, count: int, *, cancelled: bool = False) -> None:
        """`slot` now holds `count` tokens (the epoch moves: what a prompt's held prefix said of it is stale)."""
        self.slot_held[slot] = max(0, int(count))
        self.slot_epoch[slot] += 1
        sc = getattr(self, "slot_cancelled", None)
        if sc is not None and slot < len(sc):
            sc[slot] = bool(cancelled)

    def _solo_kept(self, slot, run_size: int, gen: list[int], *, cancelled: bool = False) -> None:
        """A solo run in `slot` ended: the engine keeps its prompt (`run_size` tokens) and every token it fed (all but
        the last) there."""
        if slot is None:
            return
        self._hold(slot, run_size + len(gen) - 1 if gen else 0, cancelled=cancelled)
        self.slot_used[slot] = time.time()

    def _hold_prompt(self, ids, embeddings):
        """Hand the engine the prompt once: its text to tokenize, or its ids (a picture's request, a continued one).
        The engine answers at once, whatever it is doing. Returns (handle, tokens)."""
        if isinstance(ids, PromptText):
            body = ids.text
            payload = f"PROMPT {len(body.encode('utf-8'))}{ids.header_words()}\n{body}"
        else:
            payload = "PROMPTI" + (" img" if embeddings else "") + " " + ",".join(str(int(t)) for t in ids) + "\n"
        with self.prompt_lock:                  # the answers come in the order the prompts were sent
            try:
                proc, wlock = self.proc, self._wlock()
                with wlock:
                    q, gen = self.prompt_q, self.gen
                    proc.stdin.write(payload)
                    proc.stdin.flush()
            except (OSError, ValueError, AttributeError):
                raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None
            silence = float(self.silence_s or 0)
            end = time.monotonic() + silence if silence else float("inf")
            while True:
                try:
                    line = q.get(timeout=max(0.0, min(1.0, end - time.monotonic())))
                    break
                except queue.Empty:
                    if self.gen != gen or not self.alive():
                        raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None
                    if time.monotonic() >= end:
                        raise self._batch_timeout(proc, "the engine did not answer the held prompt") from None
        if line is None:
            raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
        f = line.split()
        if f[1:2] == ["ERR"]:
            err = line[len("PROMPT ERR "):].strip()
            raise request_err(err, ids.explain(err) if isinstance(ids, PromptText) else None)
        try:
            return int(f[1]), int(f[2])
        except (IndexError, ValueError):
            raise EngineError(f"the engine's reply to a prompt was not understood: {line}") from None

    def _meet(self, handle: int, born: int) -> tuple[list[int], set[int]]:
        """The tokens each slot covers and the slots whose latest turn this prompt keeps. The caller holds the
        control lines. The engine's counts of what each idle slot holds also correct ours."""
        self._send(f"PMATCH {handle}")
        line = self._drain_control("PMATCH", born=born)
        if line is None:
            raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
        if line.startswith("ERR"):
            raise request_err(line[4:].strip())
        meet = [0] * self.batch
        turns = set()
        try:
            for b, w in enumerate(line.split()[2:self.batch + 2]):
                if w.endswith(":turn"):
                    turns.add(b)
                    w = w.removesuffix(":turn")
                match, held = (int(v) for v in w.split(":"))
                meet[b] = match
                if not self.slot_busy[b]:
                    self.slot_held[b] = held
        except ValueError:
            raise EngineError(f"the engine's reply to a prompt was not understood: {line}") from None
        return meet, turns

    def queue_depth(self) -> int:
        """Requests waiting for the engine or a free slot."""
        with self.slot_cv:
            return self.waiting + len(self.admission)

    def pick_slot(self, meet: list[int], size: int, session: str | None = None, pin_session: bool = False,
                  turns=(), prefer: int | None = None) -> int | None:
        """A free slot for a prompt of `size` tokens (caller holds slot_cv; `meet`: the tokens of it each slot's idle
        conversation covers, as the engine matched them): one of this session's own slots whose conversation this
        prompt continues first (the longest held prefix - a conversation stays where its K/V sits), then an unowned
        slot (the longest held prefix, else an empty one, then the least recently used), then the session's other
        own slot, and only then another session's: that owner lost its conversation.  None when none is free.
        With `pin_session` (per-request `x-session-conversations: 1`), the session stays on its own slot: waits if
        that slot is busy and reuses it on a new conversation rather than taking an unowned slot.
        A session may also continue its own latest turn checkpoint when the client omits the reply's thinking.
        A shared system prompt alone does not continue a conversation.
        `prefer` (see `slot_hint`): the slot this request's last pass ended in. Where no free slot holds a start of the
        prompt, it is taken instead of the least recently used one (that would wipe another conversation), when it covers
        some of the prompt and is this session's or unowned.
        Read-only: `claim_slot` records the choice."""
        if pin_session and session is not None:
            if any(self.slot_busy[b] and self.slot_owner.get(b) == session for b in self.slot_order):
                return None
        free = [b for b in self.slot_order if not self.slot_busy[b]]
        if not free:
            return None

        cancelled = getattr(self, "slot_cancelled", None)

        def is_cancelled(b):
            return bool(cancelled and b < len(cancelled) and cancelled[b])

        def held_prefix(b):
            m = meet[b]
            own_turn = b in turns and session is not None and self.slot_owner.get(b) == session
            return m if 0 < m < size and (m >= self.slot_held[b] or own_turn) else 0

        def shared_head(b):
            # a start the prompt shares with a slot's idle conversation without continuing all of it (a system prompt
            # both start with, or a cancelled turn's checkpoint after the client drops the aborted reply)
            m = meet[b]
            return m if 0 < m < size and (m >= SHARED_HEAD_MIN or is_cancelled(b)) else 0

        def best(pool: list[int]) -> int:
            top = max(pool, key=held_prefix)
            if held_prefix(top) > 0:
                return top
            head = max(pool, key=lambda b: (shared_head(b), is_cancelled(b), -self.slot_used[b]))
            if shared_head(head) > 0:
                return head
            if prefer in pool and 0 < meet[prefer] and self.slot_owner.get(prefer) in (None, session):
                return prefer
            return min(pool, key=lambda b: (self.slot_held[b] > 0, self.slot_used[b]))

        mine = [b for b in free if session is not None and self.slot_owner.get(b) == session]
        unowned = [b for b in free if b not in self.slot_owner]   # slot_owner is keyed by slot
        if mine:
            top = best(mine)
            # the hint only stands in for the least recently used slot: an unowned slot holding a start of the prompt
            # ranks above it, as it ranks above that slot
            hinted = top == prefer and meet[top] > 0 and not any(held_prefix(b) or shared_head(b) for b in unowned)
            if pin_session or held_prefix(top) > 0 or (is_cancelled(top) and shared_head(top) > 0) or self.slot_held[top] == 0 \
                    or hinted:
                return top
        if unowned:
            return best(unowned)
        return best(mine or free)

    def stamp_slot(self, stamps, slot: int) -> None:
        """A request's pass ended in `slot` (which `_hold` just updated): the next pass finds its conversation there.
        `stamps` is the request's own dict, so no other request reads it."""
        if stamps is not None:
            stamps["last_slot"] = (slot, self.gen, self.slot_epoch[slot])

    def slot_hint(self, stamps) -> int | None:
        """The slot a request's last pass ended in, if nobody has used it since: same engine generation, the epoch the
        pass left, not busy (caller holds slot_cv).  None otherwise."""
        h = stamps.get("last_slot") if stamps is not None else None
        if h is None or h[1] != self.gen:
            return None
        b = h[0]
        if not 0 <= b < min(len(self.slot_epoch), len(self.slot_busy)) or self.slot_epoch[b] != h[2] or self.slot_busy[b]:
            return None
        return b

    def slot_choice_note(self, slot: int, meet: list[int], size: int, session: str | None = None,
                         turns=()) -> str | None:
        """Why a prompt of `size` tokens went to `slot` while another slot of this session (or one no session owns) holds
        a longer start of it (at least SHARED_HEAD_MIN tokens), else None. Moving off that slot reads the start again unless the engine can copy it
        from there, so the server log says which rule moved it."""
        if not meet:
            return None
        eligible = [b for b in range(len(meet)) if self.slot_owner.get(b) in (None, session)]
        if not eligible:
            return None
        best = max(eligible, key=lambda b: meet[b])
        m = meet[best]
        if best == slot or m < SHARED_HEAD_MIN or m <= meet[slot]:
            return None
        held = self.slot_held[best]
        if self.slot_busy[best]:
            why = "it is busy"
        elif m < held and best not in turns:
            why = f"the prompt parts from it at token {m} of {held} and no turn checkpoint of it ends there"
        else:
            why = "a slot that holds less of it ranks first"
        return (f"slot {slot} takes a prompt of {size} tokens (holds {meet[slot]} of it); slot {best} holds {m} of "
                f"them ({held} held) but is not continued: {why}")

    def note_slot_choice(self, slot: int, meet: list[int], size: int, session: str | None = None, turns=()) -> None:
        line = self.slot_choice_note(slot, meet, size, session, turns)
        if line is not None:
            print(f"[server] {line}", flush=True)

    def claim_slot(self, slot: int, session: str | None) -> None:
        """Bind `slot` to `session` (caller holds slot_cv), dropping whoever held it: one slot, one owner.  A session
        keeps every slot it took: its agents' conversations may run in several at once."""
        self.slot_thread[slot] = threading.get_ident()
        if session is None:
            return
        self.slot_owner[slot] = session

    def slot_view(self) -> list[dict]:
        """Per batch slot: the thread whose request runs in it (None when idle) and the tokens it holds for the
        next turn."""
        if not self.batch:
            return []
        with self.slot_cv:
            return [{"owner": self.slot_thread[b] if self.slot_busy[b] else None, "held": self.slot_held[b]}
                    for b in range(self.batch)]
