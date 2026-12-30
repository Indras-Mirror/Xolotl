"""The engine's control channel: VRAM, sleep and wake, traces, image and video encoding, and control lines."""
from __future__ import annotations

import base64
import os
import queue
import subprocess
import threading
import time

from serve.api.logprobs import parse_line as logprob_line, token as logprob_token
from serve.engine import suspend
from serve.engine.errors import EngineDied, EngineSilent, WakeBlocked
from serve.util import vram
from serve.engine.process_lines import request_err


_WAKE = object()


def _enc_path(path) -> str:
    """Keep simple paths and quote path fields that the engine would split."""
    text = os.fspath(path)
    if not isinstance(text, str):
        raise TypeError("image encoder paths must be text")
    if "\r" in text or "\n" in text or "\0" in text:
        raise ValueError("image encoder paths cannot contain CR, LF or NUL")
    if not any(ch.isspace() or ch == '"' for ch in text):
        return text
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


class WakeEvent(threading.Event):
    """A threading.Event that notifies registered callbacks when set so waiters wake without polling."""

    def __init__(self) -> None:
        super().__init__()
        self._cb_lock = threading.Lock()
        self._callbacks: list = []

    def add_callback(self, fn) -> None:
        with self._cb_lock:
            already = self.is_set()
            if not already:
                self._callbacks.append(fn)
        if already:
            fn()

    def remove_callback(self, fn) -> None:
        with self._cb_lock:
            try:
                self._callbacks.remove(fn)
            except ValueError:
                pass

    def set(self) -> None:
        with self._cb_lock:
            super().set()
            cbs = list(self._callbacks)
            self._callbacks.clear()
        for fn in cbs:
            try:
                fn()
            except Exception:
                pass


def _attach_wake(ev, q: queue.Queue):
    """If `ev` supports callbacks, push _WAKE to `q` when `ev` is set; returns a detach callable."""
    if ev is None or not hasattr(ev, "add_callback"):
        return lambda: None
    cb = lambda: q.put(_WAKE)
    ev.add_callback(cb)
    return lambda: ev.remove_callback(cb)


# While a prompt is read the allowance grows: before the first PP line by the chunk's tokens at PP_FLOOR_TOK_S,
# afterwards a chunk may take PP_SLACK x the previous one's time.
PP_CHUNK_MAX = 32768
PP_FLOOR_TOK_S = 50.0
PP_SLACK = 3.0


class ProgressDeadline:
    """The silence allowance of one request: only genuine progress moves its deadline.

    A line the engine repeats without advancing the request (the same PP position, PL inside
    the same chunk, a logprob ahead of the token it belongs to) proves the transport is alive,
    not that the request is moving.  PP and PL carry the prompt's absolute position
    (`generate/adapter.cpp`: `base + n`), so neither can legitimately move backwards within a
    request: a repeated, lower or alternating position is not progress.  Only progress moves
    the deadline; `batch_progress`, the moment another slot's window ended, remains progress
    while this request waits.
    """

    def __init__(self, silence_s, prompt_len: int = 0, now=None) -> None:
        self.silence = float(silence_s or 0.0)
        self.allow = (self.silence + min(int(prompt_len), PP_CHUNK_MAX) / PP_FLOOR_TOK_S
                      if self.silence else 0.0)
        self._now = now or time.monotonic
        self.progress_at = self._now()
        self._read = 0
        self._live = None
        self._pt = None
        self._read_again = False

    def advance(self, allow: float | None = None) -> None:
        """Genuine progress: move the deadline, optionally to the next chunk's allowance."""
        self.progress_at = self._now()
        if allow is not None:
            self.allow = allow

    def pp(self, read: int, rate: float) -> bool:
        """A PP line: true and move the deadline only when it read past the high-water position."""
        read = int(read)
        if read <= self._read:        # repeated or lower: transport output, not progress
            return False
        chunk, self._read = read - self._read, read
        if self.silence > 0 and rate > 0:
            self.advance(allow=max(self.silence, PP_SLACK * chunk / rate))
        else:
            self.advance()
        return True

    def live(self, position: int, total: int | None = None) -> bool:
        """A PL line: true and move the deadline only when its position passed the high-water one."""
        position = int(position)
        if self._live is not None and position <= self._live[0]:
            return False
        self._live = (position, int(total) if total is not None else -1)
        self.advance()
        return True

    def resume(self, read: int) -> bool:
        """A RESUME line: the reused prefix, so the first chunk starts after it.  Only a larger prefix is new, or once a
        request the start of its second read (a model that switches its ablation on for the prompt reads it again): the
        positions count from there."""
        read = int(read)
        if read < self._read and not self._read_again:
            self._read_again = True
            self._live = None
        elif read <= self._read:
            return False
        self._read = read
        self.advance()
        return True

    def pt(self, tokens: int, max_new: int) -> bool:
        """A PT line: the engine tokenized the text.  Only a larger token count is new; the same count with another
        max_new is not prompt progress, and alternating values cannot keep the request alive."""
        tokens = int(tokens)
        if self._pt is not None and tokens <= self._pt:
            return False
        self._pt = tokens
        if self.silence > 0:
            self.advance(allow=self.silence + min(tokens, PP_CHUNK_MAX) / PP_FLOOR_TOK_S)
        else:
            self.advance()
        return True

    def token(self) -> bool:
        """A T line: a generated token, which is progress by definition."""
        self.advance(allow=self.silence)
        return True

    def window(self, tokens: int) -> bool:
        """A BT line: true and move the deadline only when the window carried at least one token."""
        if int(tokens) <= 0:
            return False
        self.advance()
        return True

    def deadline(self, batch_progress: float = 0.0) -> float:
        return max(self.progress_at, batch_progress) + self.allow

    def now(self) -> float:
        """The clock this deadline runs on (the fake clock in tests)."""
        return self._now()

    def wait(self, now: float, batch_progress: float = 0.0, cap: float = 0.5) -> float:
        return cap if not self.allow else max(0.0, min(cap, self.deadline(batch_progress) - now))

    def expired(self, now: float, batch_progress: float = 0.0) -> bool:
        return bool(self.allow) and now >= self.deadline(batch_progress)


class DeadlinePassed(Exception):
    """The request's progress deadline passed with no genuine progress among the lines already received."""


_NO_LINE = object()   # `None` in the queue is the engine's EOF: the pump's own "nothing yet" must differ


def slot_progress(line: str) -> bool:
    """Whether a batch slot line is genuine shared progress: a token-bearing BT window or a BDONE completion.

    BP carries the logprobs for a BT that follows, and an empty BT carries no tokens: neither proves a slot moved, so
    neither refreshes the shared `batch_progress` a waiting request uses as progress.
    """
    if line.startswith("BT "):
        return len(line.split()) >= 3
    return line.startswith("BDONE ")


class ProgressPump:
    """The line wait of a request: the deadline is enforced independently of queue fullness.

    `next()` returns the next line, or None when no line came before the wait.  When the deadline
    has passed it keeps returning lines already in the queue (up to `DRAIN_LIMIT`) so a terminal
    message, or a genuine-progress line that was already received, is still seen; a continuous
    backlog of non-progress lines cannot postpone the raise beyond that bound.  The caller calls
    `note_line()` when it receives a line, before handling it; a line that records genuine progress
    extends the deadline, and `next()` revalidates the live deadline (including shared batch
    progress) before acting on the latch, so that progress clears the latch.
    """

    DRAIN_LIMIT = 256

    def __init__(self, lines, clock: ProgressDeadline, batch_progress) -> None:
        self.lines, self.clock = lines, clock
        self.batch_progress = batch_progress
        self.expiring = False
        self.drained = 0

    def _batch(self) -> float:
        return self.batch_progress() if callable(self.batch_progress) else float(self.batch_progress)

    def next(self):
        while True:
            now = self.clock.now()
            if self.expiring and not self.clock.expired(now, self._batch()):
                self.expiring, self.drained = False, 0
            if self.expiring:
                self.drained += 1
                if self.drained > self.DRAIN_LIMIT:
                    raise DeadlinePassed from None
                try:
                    return self.lines.get_nowait()
                except queue.Empty:
                    raise DeadlinePassed from None
            try:
                return self.lines.get(timeout=self.clock.wait(now, self._batch()))
            except queue.Empty:
                if self.clock.expired(now, self._batch()):
                    self.expiring, self.drained = True, 0
                    continue
                return _NO_LINE

    def note_line(self) -> None:
        """When a line is received, before handling it: begin the bounded drain if the deadline passed, or clear it
        if the live allowance is still valid.  A line that then records genuine progress extends the deadline;
        `next()` revalidates before using the latch."""
        if self.clock.expired(self.clock.now(), self._batch()):
            if not self.expiring:
                self.expiring, self.drained = True, 0
        else:
            self.expiring, self.drained = False, 0


class EngineControl:
    """ProcessEngine's control commands and the wait for their answers."""

    def vram(self, reserve_mib: int | None, timeout: float = 120.0) -> dict:
        """Resize the expert cache to leave `reserve_mib` free (None: the starting reserve); returns the engine's
        figures. Caller holds the service FIFO. ValueError carries the engine's refusal."""
        return self._vram_command("VRAM" + ("" if reserve_mib is None else f" {int(reserve_mib)}"), timeout)

    def trim(self, timeout: float = 300.0) -> dict:
        """TRIM: parked and live conversations go to the disk tier and the engine gives back the RAM it can without a
        reload; returns {"before_mib", "after_mib"} (free RAM). Caller holds the service FIFO. ValueError carries the
        engine's refusal."""
        return self._vram_command("TRIM", timeout, reply="TRIM ")

    def can_sleep(self) -> bool:
        return suspend.available()

    def sleep(self, ram_check=None, timeout: float = 120.0) -> dict:
        """SLEEP: the engine gives its expert cache's VRAM back (its experts stay in RAM), then the driver moves the
        rest of its GPU state to host memory and releases the VRAM. `ram_check()`, asked once the cache is down, says
        why the rest would not fit in RAM (None: it fits). Caller holds the service FIFO and the control lines.
        ValueError: not asleep (the engine is as it was)."""
        with self.sleep_lock:
            out = self._vram_command("SLEEP", timeout)
            why = ram_check() if ram_check is not None else None
            held = None
            if why is None:
                held = vram.process_by_gpu(self.proc.pid)   # what the driver is about to move out of VRAM, per card
                why = suspend.suspend(self.proc.pid)
            if why is not None:
                self._vram_command("WAKE", timeout)
                raise why if isinstance(why, ValueError) else ValueError(why)    # a RamShort keeps its numbers
            self.parked = held
            self.asleep = True
            return out

    def wake(self, timeout: float = 120.0, vram_check=None) -> dict:
        """The driver puts the GPU state back, then WAKE refills the expert cache from RAM. `vram_check(parked)`,
        asked first, says why the VRAM the state needs is not free (None: it is); WakeBlocked then, the engine untouched
        and still asleep. EngineDied when the GPU state or the caches cannot come back: the engine is ended here, its
        death note the failed wake, so the caller's load starts it again at once."""
        with self.sleep_lock:
            why = vram_check(self.parked) if vram_check is not None else None
            if why is not None:
                raise WakeBlocked(why)
            t = time.time()
            why = suspend.resume(self.proc.pid)
            self.restore_s = time.time() - t
            if why is None:
                self.asleep = False
                try:
                    return self._vram_command("WAKE", timeout)
                except ValueError as e:                 # its caches could not come back: start it again
                    why = str(e)
            self.asleep = False
            self.silent_note = f"waking the model failed ({why})"
            self.ended = True
            self._kill_silent(self.proc)
            raise EngineDied(why)

    def eos_ids(self) -> set[int]:
        """The ids the engine ends a reply on (INFO eos_ids=a,b)."""
        return {int(i) for i in str(self.info.get("eos_ids") or "").split(",") if i}

    def _vram_command(self, command: str, timeout: float, reply: str = "VRAM ") -> dict:
        """Send a VRAM, SLEEP, WAKE or TRIM command and read its reply line (`reply`: its first word)."""
        if not self.alive():
            raise EngineDied("the engine is not running")
        what = command.split()[0]
        try:
            self._send(command)
        except EngineDied:
            self._retire(f"the {what} command failed")
            raise
        deadline = time.monotonic() + timeout
        while True:
            try:
                line = self.lines.get(timeout=max(0.1, deadline - time.monotonic()))
            except queue.Empty:
                self._retire(f"the {what} command timed out")
                raise EngineDied(f"the engine did not answer the {what} command") from None
            if line is _WAKE:
                continue
            if line is None:
                raise EngineDied("the engine ended")
            line = line.strip()
            if line.startswith("ERR"):
                raise ValueError(line[4:].strip() or f"the engine refused the {what} command")
            if line.startswith(reply):
                out = {}
                for kv in line.split()[1:]:
                    k, _, v = kv.partition("=")
                    out[k] = int(v) if v.lstrip("-").isdigit() else v
                if reply != "VRAM ":
                    return out
                self.info.update({k: out[k] for k in ("expert_slots", "vram_free_mib") if k in out})
                self.info["vram"] = out
                return out
            if time.monotonic() > deadline:
                self._retire(f"the {what} command timed out")
                raise EngineDied(f"the engine did not answer the {what} command")

    def trace(self, timeout: float = 15.0) -> dict:
        """TRACE: a flight recorder dump (--trace-ring), {"path": the file}. Asked any time, also while a request
        decodes: the line goes over stdin like STOP and the pump takes the answer to trace_q, so neither the
        service FIFO nor the control lines are waited for. One at a time. The engine's refusal (the recorder is
        off, a dump is being written, the dump did not finish) comes back as its ValueError; TimeoutError when
        it did not answer in time. Stale answers are drained before the send, but an earlier call that timed out
        can still have its dump finish during this one: the engine drops a TRACE while one is outstanding, so this
        call then returns that earlier dump's path - a fresh dump all the same."""
        run = self._run
        if not self.alive():
            raise EngineDied("the engine is not running")
        with self.trace_lock:
            q = run.trace_q
            while True:                                   # an earlier call's late answer is not this one's
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
            self._send("TRACE", target=(run.proc, run.wlock))
            deadline = time.monotonic() + timeout
            while True:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError("the engine did not answer the TRACE command")
                try:
                    line = q.get(timeout=left)
                except queue.Empty:
                    raise TimeoutError("the engine did not answer the TRACE command") from None
                if line is None:
                    raise EngineDied("the engine ended")
                line = line.strip()
                if line.startswith("TRACE ERR"):
                    raise ValueError(line[len("TRACE ERR"):].strip() or "the engine refused the trace dump")
                if line.startswith("TRACE path="):
                    return {"path": line[len("TRACE path="):]}

    def clear_cache(self, timeout: float = 300.0) -> dict:
        """CACHE CLEAR: the engine empties the conversation cache's RAM tier and deletes the disk tier's conversations
        (nothing is written on the way), and answers {"conversations", "ram_mib", "disk_conversations", "disk_mib"}.
        The line goes over stdin like STOP, so neither the service FIFO nor the control lines are held: no request in
        flight is touched, and the engine runs it once the request it is on has ended (between two batch windows when
        slots decode). One at a time. TimeoutError when it did not answer in time; it is then still queued and runs
        when the engine reaches it. The engine's refusal comes back as its ValueError."""
        run = self._run
        if not self.alive():
            raise EngineDied("the engine is not running")
        with self.cache_lock:
            q = run.cache_q
            while True:                                   # an earlier call's late answer is not this one's
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
            self._send("CACHE CLEAR", target=(run.proc, run.wlock))
            deadline = time.monotonic() + timeout
            while True:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError("the engine did not answer the CACHE CLEAR command")
                try:
                    line = q.get(timeout=left)
                except queue.Empty:
                    raise TimeoutError("the engine did not answer the CACHE CLEAR command") from None
                if line is None:
                    raise EngineDied("the engine ended")
                line = line.strip()
                if line.startswith("CACHE ERR"):
                    raise ValueError(line[len("CACHE ERR"):].strip() or "the engine refused to clear the cache")
                out = {}
                for kv in line.split()[1:]:
                    k, _, v = kv.partition("=")
                    out[k] = int(v) if v.isdigit() else v
                return out

    def live_send(self, kind: str, data: bytes = b"") -> None:
        """A message to the live conversation (src/models/minicpmo/live.hpp), any time: the engine takes it between two windows."""
        self._send(f"LIVE {kind} {base64.b64encode(data).decode()}" if data else f"LIVE {kind}")

    def live_to(self, take) -> None:
        """`take(line)` gets the conversation's LIVE lines from now on, on the reader thread, and None when the engine ends."""
        self._run.live_to = take
        if take is not None and not self.alive():
            take(None)

    ENC_TIMEOUT_S = 300.0

    def encode_images(self, jobs: list, timeout: float | None = None, *, register: bool = False) -> list[str]:
        """ENC: the engine's in-process image encoder reads each (image file, output file) of `jobs` and answers one
        `OK <n> <nx> <ny> <ms>` line per image. Caller holds the service FIFO; with batch slots the control lines are
        taken here too (a decoding slot pauses for the encode). ValueError carries the engine's refusal."""
        fields = " ".join(f"{_enc_path(img)} {_enc_path(out)}" for img, out in jobs)
        return self._encode(("ENCM " if register else "ENC ") + fields, len(jobs), "image", timeout)

    def encode_video(self, video, out, words: str = "", timeout: float | None = None) -> str:
        """ENCV: the engine's in-process encoder reads the video file and writes one record per group to `out`; its
        `OK <groups> <nx> <ny> <ms> <time,...>` line. As encode_images otherwise."""
        return self._encode(f"ENCV {_enc_path(video)} {_enc_path(out)} {words}".rstrip(), 1, "video", timeout)[0]

    def encode_audio(self, sound, out, timeout: float | None = None) -> str:
        """ENCA: the live conversation's ears read a sound file (16 kHz, mono, FP32) and write one record of its rows to `out`;
        its `OK <rows> <ms>` line. As encode_images otherwise."""
        return self._encode(f"ENCA {_enc_path(sound)} {_enc_path(out)}", 1, "sound", timeout)[0]

    def _retire(self, why: str) -> None:
        """End the engine after an encode timeout: a late reply leaves the command stream unsafe to
        reuse, so the next request restarts a fresh one; the child is stopped now, not left holding
        the VRAM the restart needs."""
        self.ended = True
        proc = self.proc
        if proc is not None and proc.poll() is None and not self.silent_note:   # a live child: retirement is the cause
            self.silent_note = why + "; the engine was retired"
            try:
                proc.kill()
                proc.wait(timeout=20)                   # restart()/close() handles one still exiting
            except (OSError, subprocess.TimeoutExpired):
                pass

    def _encode(self, command: str, replies: int, what: str, timeout: float | None) -> list[str]:
        if not self.alive():
            raise EngineDied("the engine is not running")
        timeout = self.ENC_TIMEOUT_S if timeout is None else timeout
        have_ctl = False
        if self.batch:
            turn = self._take_control(threading.Event(), 1)
            try:
                while True:
                    next(turn)
            except StopIteration:
                have_ctl = True
        try:
            self._send(command)
            deadline = time.monotonic() + timeout
            got: list[str] = []
            while len(got) < replies:
                try:
                    line = self.lines.get(timeout=max(0.1, deadline - time.monotonic()))
                except queue.Empty:
                    self._retire(f"the {what} command timed out")
                    raise EngineDied(f"the engine did not answer the {what} command") from None
                if line is _WAKE:
                    continue
                if line is None:
                    raise EngineDied("the engine ended")
                line = line.strip()
                if line.startswith("ENC ERR"):
                    raise ValueError(f"the {what} could not be read: " + (line[8:].strip() or "the engine refused it"))
                if line.startswith("ENC OK "):
                    got.append(line[4:])
                elif time.monotonic() > deadline:
                    self._retire(f"the {what} command timed out")
                    raise EngineDied(f"the engine did not answer the {what} command")
            return got
        finally:
            if have_ctl:
                self._release_control()

    def _wlock(self) -> threading.Lock:
        """The lock serializing writes, flushes and closes on `self.proc.stdin` (also for bare test instances)."""
        return self.wlock

    def _send(self, text: str, *, target=None):
        try:
            run = self._run
            proc, lock = (run.proc, run.wlock) if target is None else target
            with lock:
                proc.stdin.write(text + "\n")
                proc.stdin.flush()
        except (OSError, ValueError, AttributeError):    # the pipe is gone
            raise self._died() from None

    def _batch_timeout(self, proc, what: str) -> EngineDied:
        """Retire the process whose reply timed out, even if another request is restarting the engine."""
        with self.slot_cv:
            if self.proc is not proc or not self.alive():
                return EngineDied("the engine ended while the server waited for its reply")
            self._mark_silent()
        self._kill_silent(proc)
        return EngineSilent(f"{what}; the server ended the engine")

    def _control(self, cancel, on_token, stop_when=None, idle=None, stop_soon=None, prompt_len=0):
        """Read the control lines of a GEN/BGEN, yielding None as heartbeat and False per token (on_token gets the id).
        Ends at DONE (solo) or BADM; `stop_when()` true sends STOP once, and so does `stop_soon` once set (checked
        as well whenever the consumer comes back). `idle()` runs whenever no line came for 0.5 s: a prompt read
        beside the slots' windows sends no progress line."""
        stopped = False
        proc, lines = getattr(self, "proc", None), self.lines
        clock = ProgressDeadline(self.silence_s, prompt_len)
        pump = ProgressPump(lines, clock, lambda: getattr(self, "batch_progress", 0.0))
        beat = time.monotonic()
        lp = None                                        # the P line of the next T line (logprobs)
        detach_cancel = _attach_wake(cancel, lines)
        detach_stop = _attach_wake(stop_soon, lines)
        try:
            while True:
                if not stopped and stop_soon is not None and stop_soon.is_set() and self._ctl_mode == "solo":
                    self._send("STOP")
                    stopped = True
                if cancel.is_set() and not stopped:
                    self._send("STOP")
                    stopped = True
                try:
                    line = pump.next()
                except DeadlinePassed:
                    self._ctl_erred = True
                    raise self._batch_timeout(proc, "the engine stopped answering a batch admission or solo run")
                if line is _NO_LINE:                 # no line within the wait: heartbeat/idle only
                    if cancel.is_set() and not stopped:
                        self._send("STOP")
                        stopped = True
                    if idle is not None:
                        idle()
                    if time.monotonic() - beat >= 10.0:
                        beat = time.monotonic()
                        yield None
                    continue
                if line is _WAKE:
                    continue
                beat = time.monotonic()
                pump.note_line()
                if line is None:
                    raise self._died()
                if line.startswith("P "):
                    lp = logprob_line(line.split()[1:])
                    continue
                if line.startswith("T "):
                    clock.token()
                    on_token(logprob_token(int(line[2:]), lp))
                    lp = None
                    if not stopped and (cancel.is_set() or (stop_when is not None and stop_when())):
                        self._send("STOP")
                        stopped = True
                    yield False                              # a token (not a heartbeat)
                elif line.startswith("PP "):
                    f = line.split()
                    if len(f) >= 3 and f[1].isdigit() and f[2].isdigit():
                        self._note_read(f)
                        self.prefill_tok_s_mean = float(f[4]) if len(f) >= 5 else None
                        clock.pp(f[1], self.prefill_tok_s_mean or 0.0)
                    if not stopped and cancel.is_set():
                        # stop during the prompt read, not after the first token
                        self._send("STOP")
                        stopped = True
                    yield None
                elif line.startswith("PL "):
                    self._note_live(line)
                    f = line.split()
                    if len(f) >= 3 and f[1].isdigit() and f[2].isdigit():
                        clock.live(f[1], f[2])
                    if not stopped and cancel.is_set():
                        self._send("STOP")
                        stopped = True
                    yield None
                elif line.startswith("RESUME "):
                    self._note_resume(line)
                    f = line.split()
                    if len(f) > 1 and f[1].isdigit():
                        clock.resume(f[1])
                elif line.startswith("DONE"):
                    self._parse_done(line)
                    self._last_done = line
                elif line.startswith("BWAIT "):             # no KV room for the admission now: nothing ran
                    self._ctl_result = ("wait",)
                    return
                elif line.startswith("BADM "):
                    f = line.split()
                    # BADM <slot> 1: continues, the admission's token already sent; 2: continues, no token yet (the slot's
                    # first window makes it); 0: done
                    self._ctl_result = ("badm", len(f) >= 3 and f[2] in ("1", "2"), len(f) >= 3 and f[2] == "2")
                    return
                elif line.startswith("YIELDED "):            # <slot> <tokens read> after BYIELD
                    f = line.split()
                    if len(f) >= 3 and f[1].lstrip("-").isdigit() and f[2].isdigit():
                        self._yielded = (int(f[1]), int(f[2]))
                elif line.startswith("ERR"):
                    self._ctl_erred = True                   # the engine refused it and is idle: no DONE follows
                    raise request_err(line[4:].strip())
                if line.startswith("DONE") and self._ctl_mode == "solo":
                    self._ctl_result = ("done", None)
                    return
        finally:
            detach_cancel()
            detach_stop()

    def _drain_control(self, until: str | tuple[str, ...], born: int | None = None):
        """Drain through the reply, retiring the child if the control stream goes quiet before its terminator."""
        proc, lines = self.proc, self.lines
        silence = float(self.silence_s or 0)
        heard = time.monotonic()
        while True:
            if born is not None and (self.gen != born or not self.alive()):
                return None
            try:
                wait = 1.0 if not silence else max(0.0, min(1.0, heard + silence - time.monotonic()))
                line = lines.get(timeout=wait)
            except queue.Empty:
                if silence and time.monotonic() >= heard + silence:
                    raise self._batch_timeout(proc, f"the engine stopped answering while waiting for {until}")
                continue
            if line is _WAKE:
                continue
            if line is None:
                return None
            heard = time.monotonic()
            if line.startswith("DONE"):
                self._parse_done(line)
            if line.startswith(until) or line.startswith("ERR"):
                return line
