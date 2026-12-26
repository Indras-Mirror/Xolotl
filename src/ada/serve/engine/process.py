"""ProcessEngine: one resident `xolotl --serve` child process, driven over stdin and stdout.

Protocol (one line each):
  * start: stdout `INFO k=v ...` lines, then `READY <ctx> [stop]` (stop: STOP is honoured mid-request). A session state that
    grows with its conversations says how far in its INFO facts: `kv_room=<target>:<bytes>:<tokens>`, the VRAM the state on
    <target> (`cuda<N>`) can still take beyond what the load's `xolotl load: kv` lines backed there, and the tokens its
    sessions hold together then (the ceiling of the start's `kv` line).
  * solo: `GEN <max_new> [k=v ...] <ids>` (GENI with embeddings) -> `T <id>`, `PP <read> <total> ...`,
    `RESUME <n> [<prompt> <max_new>]`, then `DONE ...` (its last fields: the run's decode windows, then its net
    prompt-read ms); `STOP` ends it early. With `logprobs=K` each `T` line follows its
    `P <id> <lp> [<id>:<lp> ...]` line (the pick's log probability and the K likeliest tokens). `ERR ...` is a failure; a prompt that does not fit the
    context is `ERR <context_overflow|context_no_room> prompt=N [max_new=N] context=N [slot=N]: <message>`, one the KV
    pool cannot back with nothing running that could give room back `ERR context_kv_room prompt=N: <message>` (the
    message ends with the pool's reason); the server answers each as a request over the context (a 400).
  * any time after READY: `CONV parked=N bytes=N evictions=N refused=N [restored=N restored_ms=X] [disk_*]`, the
    conversation cache's figures after a park or a restore (never a reply line, like INFO).  With a disk tier the
    `disk_*` words carry its own figures since the start, kept apart from the RAM tier's: `disk_files`, `disk_bytes`,
    `disk_counted` (what the budget holds) and `disk_budget`, totals `disk_written`, `disk_written_bytes`,
    `disk_whole_bytes`, `disk_read_bytes`, `disk_restored`, `disk_evicted`, `disk_dropped`, the streamed-path subset
    `disk_streamed`, `disk_streamed_bytes` and `disk_kv_in_files`, and the gate refusals `disk_refused_budget`,
    `disk_refused_volume` and `disk_refused_queue`.
  * solo, text (INFO text_prompt=1): `GENT <max_new> [k=v ...] <nbytes> [plain=a:b,...] [cut=c,...]`, a newline, then
    nbytes of raw UTF-8: the engine tokenizes (control literals on; `plain` byte spans are text; pre-tokenizing starts
    afresh at each `cut` byte offset, an encoder's segment boundary) and answers like a GEN, with
    `PT <n> <max_new>` before the first PP line. `clip=1` cuts max_new to the room the context leaves after the prompt.
    A held prompt or an id continuation also carries `clip=1` when its cap can follow a longer spelling in the cache.
    The slot and batch forms are SGENT and BGENT; the server uses only GENT.
  * held prompts (--batch): `PROMPT <nbytes> [plain=a:b,...] [cut=c,...]` + text (the engine tokenizes) or `PROMPTI [img] <ids>` ->
    `PROMPT <handle> <n>` at once, even while a request runs (or `PROMPT ERR <why>`). `PMATCH <handle>` -> `PMATCH
    <handle> <match>:<held>[:turn] ...`, one entry per slot: the tokens of the prompt the slot's idle conversation continues
    (its reply the client sent back, cut into other pieces, still counts; another conversation sharing a head does not)
    and the tokens it holds. A partial match marked `turn` keeps the slot's latest turn checkpoint.
    `BGEN`/`SGEN` then name the prompt where the ids go: `#<handle>[+<id>,...]` (the ids a request that ran in several
    engine runs adds after it); `PFREE <handle>` drops it.
  * batch slots: `BGEN <slot> ...` -> `BADM <slot> <continues>`, `BT <slot> <id>`, `BDONE <slot> <n> <finish> <ms> [<drafts accepted> <drafts offered> [<windows> [<expert hits> <expert lookups> <offloaded> [<ssd lookups> [<pend_read_ms> [<main card ms> <CPU ms> <second card ms> <drive ms>]]]]]]`
    (finish `room`: the KV pool had no room for the slot to go on); `BWAIT <slot>` instead of BADM: the KV pool has no
    room for the request now, it waits for a slot's BDONE and asks again; with
    `logprobs=K`, one `BP <slot> <id> <lp> [...]` line per kept pick ahead of its `BT` line;
    `BSTOP <slot>`; `BYIELD <slot>` makes a long prompt read give way (answered by `YIELDED <slot> <n>`);
    `more=1` on a BGEN: another request waits to be admitted, so the engine waits briefly for its lines before its next round.
  * solo in a slot (INFO solo_any_slot=1): `SGEN <slot> <max_new> [k=v ...] <ids>` (SGENI with embeddings) is a GEN on
    that slot's own state, answered like a GEN.
  * `VRAM [mib]` -> `VRAM k=v ...`; `QUIT` ends the engine.
  * `TRACE` -> `TRACE path=<file>` with a flight recorder dump (`--trace-ring`), or `TRACE ERR <why>` (a dump
    is being written, the recorder is off, the dump did not finish).  At any time, also while a request decodes;
    one TRACE at a time, one that comes while a dump has not finished is dropped.  A long decode gap
    (`--trace-gap-ms MS`) dumps the recorder on its own too, at most once a minute.
  * `ENC <image> <out> [<image> <out> ...]` (--vision): one `ENC OK <n> <nx> <ny> <ms>` per image, or `ENC ERR`;
    `ENCM`, advertised by `INFO media_cache=1`, also returns a `media=<handle>` for the engine-owned rows.
    A GENI embeddings file may then contain `SVM1` and one handle per image, each on its own line.
    Missing handles return `ERR media cache miss` before consuming any prompt cells.
    `ENCV <video> <out> [k=v ...]`: one `ENC OK <groups> <nx> <ny> <ms> <time,...>`, or `ENC ERR`. At start a
    `VIDEO on|off ...` line says whether the encoder reads video.
  * Requests share one pipe, serialized by the service FIFO (batch: by the `ctl` lock).
"""
from __future__ import annotations

import json
import math
import os
import queue
import signal
import subprocess
import threading
import time
from functools import cached_property
from pathlib import Path

from serve.api.grammar import GPROMPT_KEY, REQUEST_KEY as GRAMMAR_KEY, engine_key as grammar_key, gprompt_key
from serve.api.logit_bias import REQUEST_KEY as BIAS_KEY, engine_key as bias_key
from serve.api.logprobs import REQUEST_KEY as LOGPROBS_KEY, engine_key as logprobs_key
from serve.engine import lifeline, suspend
from serve.engine.console import LINES as CONSOLE_LINES, ConsoleLines  # noqa: F401
from serve.engine.process_run import EngineRun, FATAL_PREFIXES  # noqa: F401
from serve.engine.flags import flag_int, flag_value
from serve.engine.errors import SETTINGS_REFUSED_EXIT, EngineDied, EngineSilent, EngineStartError, EngineStuck
from serve.engine.slots import AdmissionQueue
from serve.prompt import CLIP_KEY, REPLY_KEY
from serve.util.loglevel import unstamp
from serve.util.text import valid_think_close, valid_think_close_seq
from serve.engine.progress import narrate_start, start_errors, start_failure_hint, start_last_line
from serve.engine.process_lines import (engine_line, frame_pipes,
                                        info_facts, info_kv_rooms, log_unparsed, pump_lines, relay_auto_flags,
                                        stamped_writer)
from serve.engine.process_lines import AUTO_FLAGS, PreemptClock, conversation_facts, request_err  # noqa: F401
from serve.engine.process_control import slot_progress  # noqa: F401
from serve.engine.process_control import EngineControl
from serve.engine.process_control import WakeEvent, _WAKE, _attach_wake  # noqa: F401
from serve.engine.process_slots import EngineSlots
from serve.engine.process_batch import EngineBatch
from serve.engine.process_batch import SLOT_MARGIN  # noqa: F401
from serve.engine.process_solo import EngineSolo


# A running request whose engine prints nothing for this long is out of step: the engine is ended and the request
# fails. ProcessEngine.silence_s overrides it (0: wait forever).
ENGINE_SILENCE_S = 300.0
# The read of the engine's READY line has a timeout: a blocking read that never returns would hold the request turn
# for good (the engine sits idle, so no watchdog fires). Generous: a cold model load is not a hang. A process that
# says nothing for this long is ended, and the next request starts it again.
ENGINE_READY_S = 900.0
QUIT_S = 20.0            # an engine's time to end after QUIT
QUIT_DISK_S = 300.0      # ... with a disk tier: it writes the conversations it holds first


REQUEST_LINES = False    # --request-lines: echo each request's DONE figures on stdout
PENALTY_LAST_N_DEFAULT = 64  # the penalty window of a request that sets a penalty but no penalty_last_n


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _run_field(name):
    """Keep the engine attribute API while replacing all child state with one assignment."""
    return property(lambda engine: getattr(engine._run, name),
                    lambda engine, value: setattr(engine._run, name, value))


class ProcessEngine(EngineControl, EngineSlots, EngineBatch, EngineSolo):
    """The resident engine process. Per-request sampling goes as `k=v` keys between max_new and the ids;
    an absent or zero temperature is greedy and not forwarded."""
    silence_s = ENGINE_SILENCE_S         # kept across restart()
    slot_drafts = {}                     # batch slot -> (accepted, offered, time) of its last BDONE, counts None when absent
    batch = 0                            # --batch: the engine's batch slots (0: one request at a time)
    takes_text = True                    # generate() accepts a PromptText (sent as GENT when the engine can tokenize)
    stderr_sink = None                   # callable(line): engine stderr when there is no log file
    quit_s = QUIT_S

    @cached_property
    def _run(self) -> EngineRun:
        # Adapters that supply a running process directly skip our launch handshake.
        return EngineRun(ended=False)

    proc = _run_field("proc")
    wlock = _run_field("wlock")
    log = _run_field("log")
    pump = _run_field("pump")
    err_pump = _run_field("err_pump")
    ended = _run_field("ended")
    silent_note = _run_field("silent_note")
    last_err = _run_field("last_err")
    lines = _run_field("lines")
    prompt_q = _run_field("prompt_q")
    trace_q = _run_field("trace_q")
    cache_q = _run_field("cache_q")
    slot_q = _run_field("slot_q")
    slot_ends = _run_field("slot_ends")
    batch_progress = _run_field("batch_progress")
    console = _run_field("console")
    preempts = _run_field("preempts")
    info = _run_field("info")
    conversation = _run_field("conversation")
    conversation_totals = _run_field("conversation_totals")
    load_status = _run_field("load_status")

    # `last`: figures of the last DONE line; per thread with batch slots, since requests run concurrently.
    @property
    def last(self):
        if self.batch:
            tl = self.__dict__.setdefault("_tl", threading.local())
            if not hasattr(tl, "last"):
                tl.last = {}
            return tl.last
        return self.__dict__.get("_last", {})

    @last.setter
    def last(self, value):
        self.__dict__["_last"] = value
        if self.batch:
            tl = self.__dict__.setdefault("_tl", threading.local())
            tl.last = value

    # The batch windows of the engine run in progress on this thread: (windows, tokens in them), counted from its
    # `BT` lines. Only the live figure of the status page; a finished request's windows are the engine's own (`windows`
    # on DONE and BDONE), which also cover its solo runs and every pass.
    def window_stats(self) -> tuple[int, int]:
        tl = self.__dict__.setdefault("_wtl", threading.local())
        return getattr(tl, "windows", 0), getattr(tl, "tokens", 0)

    def _count_window(self, tokens: int) -> None:
        tl = self.__dict__.setdefault("_wtl", threading.local())
        tl.windows, tl.tokens = getattr(tl, "windows", 0) + 1, getattr(tl, "tokens", 0) + tokens

    def _reset_windows(self) -> None:
        tl = self.__dict__.setdefault("_wtl", threading.local())
        tl.windows = tl.tokens = 0

    # `read_ms`: prompt-read time of the request in progress, summed over its engine runs (per thread with batch slots).
    @property
    def read_ms(self) -> float:
        if self.batch:
            return getattr(self.__dict__.setdefault("_tl", threading.local()), "read_ms", 0.0)
        return self.__dict__.get("_read_ms", 0.0)

    @read_ms.setter
    def read_ms(self, value: float):
        self.__dict__["_read_ms"] = value
        if self.batch:
            self.__dict__.setdefault("_tl", threading.local()).read_ms = value

    # Net read milliseconds and tokens across the request's reporting runs. None means no run reported them.
    @property
    def net_read(self) -> tuple[float, int] | None:
        if self.batch:
            return getattr(self.__dict__.setdefault("_tl", threading.local()), "net_read", None)
        return self.__dict__.get("_net_read")

    @net_read.setter
    def net_read(self, value: tuple[float, int] | None):
        if self.batch:
            self.__dict__.setdefault("_tl", threading.local()).net_read = value
        else:
            self.__dict__["_net_read"] = value

    # The prompt read of the request in progress on this thread (`progress` is the last line of any request):
    # {"read", "total", "ms"} from its PP/PL lines and "cache" from its RESUME line.
    def prompt_progress(self) -> dict:
        return dict(getattr(self.__dict__.setdefault("_ptl", threading.local()), "state", None) or {})

    def _note_read(self, f: list[str]) -> None:
        """A `PP`/`PL <position> <total> <ms> <tok/s>` line: this thread's read, as well as `progress`."""
        self.progress = (int(f[1]), int(f[2]))
        tl = self.__dict__.setdefault("_ptl", threading.local())
        state = dict(getattr(tl, "state", None) or {})
        state.update(read=int(f[1]), total=int(f[2]))
        try:
            state["ms"] = float(f[3])
        except (IndexError, ValueError):
            pass
        tl.state = state

    def _note_resume(self, line: str) -> None:
        """A `RESUME <reused> [<prompt> <max_new>]` line: reused tokens and post-respell prompt/cap."""
        f = line.split()
        try:
            n = int(f[1])
        except (IndexError, ValueError):
            return
        update = {"cache": n}
        if len(f) >= 4:
            try:
                eff_prompt, eff_cap = int(f[2]), int(f[3])
                if eff_prompt > 0 and eff_cap > 0:
                    update["prompt"] = eff_prompt
                    update["cap"] = eff_cap
            except ValueError:
                pass
        tl = self.__dict__.setdefault("_ptl", threading.local())
        tl.state = {**(getattr(tl, "state", None) or {}), **update}

    def _set_resume_effective(self, eff_prompt: int | None, eff_cap: int | None) -> None:
        """Update this thread's live prompt/cap in logical pass coordinates after a batch sub-run commits."""
        tl = self.__dict__.setdefault("_ptl", threading.local())
        state = dict(getattr(tl, "state", None) or {})
        if eff_prompt is not None:
            state["prompt"] = eff_prompt
        if eff_cap is not None:
            state["cap"] = eff_cap
        tl.state = state

    def _reset_read(self) -> None:
        self.__dict__.setdefault("_ptl", threading.local()).state = None

    def __init__(self, engine_bin: str, args: list[str], cwd: str | None = None, log: str | None = None,
                 env: dict | None = None, lazy: bool = False):
        self.spawn = (engine_bin, list(args), cwd, log, env)   # to start it again
        self.model_path = flag_value(args, "--model") or ""
        self.quit_s = QUIT_DISK_S if (flag_value(args, "--conversation-cache-disk-mib") or "0") != "0" else QUIT_S
        self.log_path = log

        # Waiters and their locks belong to the server, including across failed launch attempts.
        self.slot_cv = threading.Condition()
        self.sleep_lock = threading.RLock()
        self._slot_drafts_lock = threading.Lock()
        self.gen = 0
        self.starting = self.loading = False
        self.waiting = 0                            # requests waiting for ctl
        self.admitting = 0
        self.wait_lens: list[list[int]] = []        # their prompt lengths
        self.ctl_epoch = 0                          # times ctl was taken
        self.ctl = threading.Lock()                 # one admission or solo request at a time
        self.admission = AdmissionQueue()           # requests waiting for a free slot
        self.prompt_lock = threading.Lock()         # one held prompt asked at a time: its answers come in order
        self.trace_lock = threading.Lock()          # one TRACE command at a time, across a restart
        self.cache_lock = threading.Lock()          # one CACHE CLEAR at a time, across a restart

        self._start(lazy=lazy)

    def _start(self, *, lazy=False):
        engine_bin, args, cwd, log, env = self.spawn
        with self.slot_cv:
            self._run = EngineRun(ended=True)
            self.batch = 0
        self.unloaded = lazy
        self.asleep = False              # its GPU state suspended by the driver (sleep/wake)
        self.parked = None               # the VRAM that state held on each card ({gpu: MiB}) from NVML at the sleep; None: unknown
        self.restore_s = 0.0             # the driver's part of the last wake
        self.max_context = flag_int(args, "--max-context") or 0   # the engine's own at READY
        self.configured_ctx = self.max_context          # configured --max-context, kept across start() before first READY
        self.can_stop = False            # READY <ctx> stop
        self.last = {}
        with self._slot_drafts_lock:
            self.slot_drafts = {}
        self.video = None                # the in-engine encoder's VIDEO line: "on ..." or "off <reason>"
        self.prefill_tok_s_mean = None
        self.progress = None             # (read, total) prompt tokens, from PP lines
        try:                            # a release's BUILD.json gives its version
            self.info["version"] = json.loads((Path(engine_bin).parent / "BUILD.json").read_text()).get("version")
        except (OSError, ValueError):
            self.info["version"] = None
        if lazy:
            return
        if log:
            Path(log).parent.mkdir(parents=True, exist_ok=True)   # open() creates the file, not its folder: a deleted cache dir must not wedge the start
            self._rotate_log(log)
        loading = threading.Event()                     # set once READY: stops the narrator
        kv_rooms: list = []                             # INFO kv_room words, all in before READY: the narrator's kv line
        narrator = None
        try:
            self.log = open(log, "a", encoding="utf-8") if log else subprocess.DEVNULL
            log_start = os.path.getsize(log) if log else 0
            self.log_start = log_start
            if log:
                visible = (env or os.environ).get("CUDA_VISIBLE_DEVICES", "")
                gpus = [int(x) for x in visible.split(",") if x.strip().isdigit()]
                narrator = threading.Thread(target=narrate_start, args=(log, log_start, loading),
                                            kwargs={"gpus": gpus, "on_progress": self._run.note_load, "kv_rooms": kv_rooms},
                                            daemon=True)
                narrator.start()
            self.max_context = 0
            ready_q = self._launch(engine_bin, args, cwd, log, env)
            failure = self._wait_ready(ready_q, kv_rooms)
        except BaseException:
            self._abort_start(kill=True)
            raise
        finally:
            loading.set()
            if narrator is not None and narrator.ident is not None:
                narrator.join(2)
                try:
                    self.log_ready_pos = os.path.getsize(log)
                except OSError:
                    self.log_ready_pos = 0
        if failure is not None:
            self._abort_start(kill=bool(failure))
            if failure:
                reason = failure
            elif errors := start_errors(log, log_start):
                reason = "; ".join(dict.fromkeys(errors))
            else:
                reason = start_last_line(log, log_start) or "the engine exited before it was ready"
            raise EngineStartError(reason + start_failure_hint(log, log_start), log)
        try:
            self._activate(args)
        except BaseException:
            self._abort_start(kill=True)
            raise

    def _launch(self, engine_bin, args, cwd, log, env):
        sink = None if log else ProcessEngine.stderr_sink
        stamped = log and self.log
        try:
            proc = lifeline.popen([engine_bin, "--serve", *args], cwd=cwd, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE if sink or stamped else self.log,
                                  text=True, encoding="utf-8", errors="replace", bufsize=1, env=env)
            with self.slot_cv:
                self.proc = proc
        except OSError as e:                            # missing or not executable: nothing started, so this is a start error
            # Windows CreateProcess errors can omit the executable that failed to launch.
            reason = str(e) if e.filename else f"{Path(engine_bin).name}: {e}"
            raise EngineStartError(f"the engine could not be started: {reason}", log) from e
        frame_pipes(proc, sink is not None or bool(stamped))
        if stamped:
            sink = stamped_writer(self.log)
        if sink:
            self.err_pump = self._run.start_reader(pump_lines, proc.stderr, sink)
        # the lines come from a thread up to READY, so the read can time out and the rest of the stream stays for _pump
        ready_q: queue.Queue = queue.Queue()
        self.pump = self._run.start_reader(self._ready_pump, proc, ready_q, self.log)
        return ready_q

    def _wait_ready(self, ready_q, kv_rooms):
        """None on success, an empty string on EOF (use the log), otherwise the reason to kill the child."""
        ready_deadline = time.monotonic() + ENGINE_READY_S
        while True:
            left = ready_deadline - time.monotonic()
            if left <= 0:
                return f"the engine did not report READY within {ENGINE_READY_S:.0f} s"
            try:
                line = ready_q.get(timeout=left)
            except queue.Empty:
                continue
            if line is None:
                return ""
            if relay_auto_flags(line):
                continue
            if line.startswith("INFO "):
                self.info.update(info_facts(line))
                kv_rooms.extend(info_kv_rooms(line))
            if line.startswith("VIDEO "):                # whether the in-engine encoder reads video
                self.video = line[6:].strip()
            if line.startswith("READY"):
                f = line.split()
                try:
                    context = int(f[1])
                    slots = int(self.info.get("batch_slots") or 0)
                    if context <= 0 or slots < 0:
                        raise ValueError
                except (IndexError, ValueError, TypeError):
                    return "the engine reported invalid READY or batch slot data"
                self.max_context = context
                self.can_stop = "stop" in f[2:]
                self.batch = slots
                return None

    def _abort_start(self, *, kill):
        self.ended = True
        if self.proc is not None:
            if kill:
                try:
                    self.proc.kill()
                except OSError:
                    pass
            try:
                self.proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
        self._run.release()

    def _activate(self, args):
        proc = self.proc
        self.known_ctx = self.max_context   # survives a failed restart
        # an engine's own version (INFO engine=) beats the BUILD.json fallback
        if self.info.get("engine"):
            self.info["version"] = str(self.info["engine"])
        # the engine reports the slots it actually runs (INFO batch_slots=N), possibly fewer than asked
        asked = flag_int(args, "--max-running") or 0
        # A solo engine has no batch_slots word but can still serve one request.
        if asked:
            self.info.update(batch_slots_asked=asked, batch_slots_granted=self.batch or 1)
        if asked and (self.batch or 1) != asked:
            print(f"[server] warning: {asked} running requests asked, the engine runs {self.batch or 'one'}", flush=True)
        self.slot_order = list(range(self.batch))
        self.slot_q = [queue.Queue() for _ in range(self.batch)]
        self.slot_busy = [False] * self.batch
        # tokens each slot holds (the engine's count, kept up to date as requests end), when it was last used, and a
        # count of its changes: what a prompt's held prefix said of the slot is stale once the slot changed
        self.slot_held: list[int] = [0] * self.batch
        self.slot_used = [0.0] * self.batch
        self.slot_epoch = [0] * self.batch
        self.slot_cancelled = [False] * self.batch
        # session identity (a load-balancer header) -> the slots its conversations run in, one owner per slot: a
        # conversation stays in the slot where its K/V sits, so its next turn continues it instead of being admitted
        # wherever and copied in.  A session may hold several slots: parallel agents of one session (a subagent
        # sends its parent's header), a retry while the first request runs.
        self.slot_owner: dict[int, str] = {}
        # the request thread that last took each slot: the slot table shows a running request on its own slot
        self.slot_thread: list[int | None] = [None] * self.batch
        self._yielded = None                            # (slot, tokens read) of a read that gave way
        self._ctl_erred = False                         # the control lines ended on an ERR
        with self.slot_cv:
            self.ended = False
            self.pump = self._run.start_reader(self._run.read_output, proc, self.slot_cv)
            self.gen += 1
        with self.wlock:                                # the console's figures from now on
            try:
                proc.stdin.write("STATS\n")
                proc.stdin.flush()
            except (OSError, ValueError, AttributeError):
                pass

    @staticmethod
    def _ready_pump(proc, out: queue.Queue, log=None) -> None:
        """The engine's first lines up to READY, for a read that can time out; None when its output closed first."""
        done = False
        try:
            for line in proc.stdout:
                line = engine_line(line)
                log_unparsed(line, log)
                out.put(line)
                if line.startswith("READY"):
                    done = True
                    return
        except (OSError, ValueError):                   # the pipe closed under us (the engine was killed)
            pass
        finally:
            if not done:
                out.put(None)

    def _pump(self):
        self._run.read_output(self.proc, self.slot_cv)

    _NT_CRASH_CODES = {
        0x40000015: "STATUS_FATAL_APP_EXIT",
        0xC0000005: "STATUS_ACCESS_VIOLATION",
        0xC0000006: "STATUS_IN_PAGE_ERROR",
        0xC000001D: "STATUS_ILLEGAL_INSTRUCTION",
        0xC0000094: "STATUS_INTEGER_DIVIDE_BY_ZERO",
        0xC00000FD: "STATUS_STACK_OVERFLOW",
        0xC0000135: "STATUS_DLL_NOT_FOUND",
        0xC000013A: "STATUS_CONTROL_C_EXIT",
        0xC0000374: "STATUS_HEAP_CORRUPTION",
        0xC0000409: "STATUS_STACK_BUFFER_OVERRUN",
        0xE06D7363: "C++ exception",
    }

    @staticmethod
    def _rotate_log(path: str, max_bytes: int = 10 << 20) -> None:
        try:
            if os.path.getsize(path) >= max_bytes:
                os.replace(path, path + ".1")
        except OSError:
            pass

    @classmethod
    def _format_exit_status(cls, rc: int | None) -> str:
        """Human-readable exit status, decoding POSIX signals and Windows NTSTATUS crash codes."""
        if rc is None:
            return "the engine ended (no exit status)"
        if rc < 0:
            try:
                return f"the engine was killed by {signal.Signals(-rc).name}"
            except ValueError:
                return f"the engine was killed by signal {-rc}"
        if rc in cls._NT_CRASH_CODES:
            return f"the engine crashed (0x{rc:08X} {cls._NT_CRASH_CODES[rc]})"
        if rc >= 0x80000000:
            return f"the engine crashed (0x{rc:08X})"
        return f"the engine exited (code {rc})"

    def _died(self) -> EngineDied:
        return EngineDied(self.death_note())

    def death_note(self) -> str:
        """What is known of why the engine ended: its exit code or signal and its last error line, never a guess."""
        if getattr(self, "silent_note", None):          # the server ended it
            return self.silent_note
        tail = ""
        try:
            with open(self.log_path, "rb") as f:
                f.seek(0, 2)
                size = f.tell()
                start = getattr(self, "log_start", None)
                if isinstance(start, bool) or not isinstance(start, int):
                    start = max(0, size - 4096)      # no boundary recorded: the bounded tail
                if 0 <= start <= size:               # a boundary outside the file is not this run's: nothing to attribute
                    f.seek(max(start, size - 4096))
                    tail = f.read(4096).decode("utf-8", "replace")
        except (OSError, TypeError):
            pass
        for line in reversed(tail.splitlines()):
            if "issue #29" in line:
                return "the engine's watchdog stopped it: " + line.strip()
        proc = self.proc                                 # None between restart's close and start
        if proc is None:
            proc = getattr(self, "_reaped", None)        # a reaped child keeps its exit status
        rc = proc.poll() if proc is not None else None
        if rc is None and proc is not None and getattr(self, "ended", False):
            try:                                         # its output closed: the exit status follows at once
                rc = proc.wait(timeout=2)
            except (subprocess.TimeoutExpired, AttributeError):
                pass
        status = self._format_exit_status(rc)
        if (rc is None or rc >= 0) and self.last_err:    # its last stdout words
            return f"{status} after it reported: {self.last_err}"
        raw_lines = [unstamp(x) for x in tail.splitlines()]
        err_idx = next((i for i in range(len(raw_lines) - 1, -1, -1)
                        if ": error: " in raw_lines[i] or raw_lines[i].lstrip().startswith("ERR")), None)
        if err_idx is not None:
            block = [raw_lines[err_idx].strip()]
            for nxt in raw_lines[err_idx + 1:]:
                if nxt.startswith(("  ", "\t")) and nxt.strip():
                    block.append(nxt.strip())
                else:
                    break
            return f"{status}, last error in its log: {' | '.join(block)}"
        lines = [x.strip() for x in raw_lines]
        last = next((x for x in reversed(lines) if x.startswith("xolotl")), "")
        return f"{status}, last log line: {last}" if last else f"{status}, nothing in its log"

    def alive(self) -> bool:
        run = self._run
        proc = run.proc
        return proc is not None and not run.ended and proc.poll() is None

    def exit_code(self):
        proc = self.proc
        if proc is None:
            return None
        try:
            return proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            return None

    def unload(self):
        """Release GPU/RAM between requests, retaining the spawn config for automatic reloading."""
        with self.sleep_lock:
            self.close()
            self.unloaded = True

    def discard(self):
        """End the engine without giving a sleeping one its GPU state back: the VRAM it left is in use by another model,
        so it is killed where it sleeps and its RAM-only conversations are lost."""
        with self.sleep_lock:
            if self.asleep and self.proc is not None:
                self.asleep = False
                try:
                    self.proc.kill()
                    self.proc.wait(timeout=20)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            self.unload()

    def held_mib(self) -> int | None:
        """The RAM this engine's process holds besides file-backed pages: anonymous and shared memory from
        /proc/PID/status; None where that is unreadable."""
        try:
            with open(f"/proc/{self.proc.pid}/status", encoding="ascii") as f:
                kb = {k: int(v.split()[0]) for k, _, v in (line.partition(":") for line in f)
                      if k in ("RssAnon", "RssShmem")}
        except (OSError, AttributeError, ValueError, IndexError):
            return None
        return sum(kb.values()) >> 10 if len(kb) == 2 else None

    RESTART_RETRY_S = 15.0   # between restart() tries, for VRAM to be released

    def restart(self, tries: int = 3):
        """Start the engine again after it died; a start that exits before READY is retried."""
        with self.sleep_lock:
            self._restart(tries)

    def _restart(self, tries):
        # A solo start omits batch_slots and a full grant omits the reason for a reduction.
        info = {k: v for k, v in self.info.copy().items() if not k.startswith("batch_slots")}
        with self.slot_cv:
            self.starting = True                 # prepare() answers 503 meanwhile
        self.loading, self.load_status = True, {}
        try:
            self.close()
            for i in range(tries):
                try:
                    self._start()
                    for key, value in info.items():
                        self.info.setdefault(key, value)
                    break
                except EngineStartError as e:
                    if self.proc is None:               # the program could not be started: a retry cannot help
                        raise
                    try:
                        self.proc.wait(timeout=60)
                    except (subprocess.TimeoutExpired, OSError):
                        pass
                    if self.proc.poll() is None:
                        raise EngineStuck("the engine is still releasing GPU/RAM; retry starting after it exits") from None
                    if i == tries - 1 or self.proc.returncode == SETTINGS_REFUSED_EXIT:   # refused its settings: so would a retry
                        raise
                    print(f"[server] warning: the engine did not start (try {i + 1} of {tries}): {e}; retrying in "
                          f"{self.RESTART_RETRY_S:g} s", flush=True)
                    time.sleep(self.RESTART_RETRY_S)
        finally:
            self.loading = False
            with self.slot_cv:                   # wake the requests that waited through the restart
                self.starting = False
                self.slot_cv.notify_all()

    def _parse_done(self, line):
        f = line.split()
        self.read_ms = getattr(self, "read_ms", 0.0) + float(f[3])
        self.last = {"generated": int(f[1]), "prompt_tokens": int(f[2]), "prompt_ms": float(f[3]),
                     "decode_ms": float(f[4]), "finish": f[5]}
        pp = self.prompt_progress() if hasattr(self, "prompt_progress") else {}
        if pp.get("cap"):
            self.last["effective_cap"] = pp["cap"]
        if pp.get("prompt"):
            self.last["effective_prompt"] = pp["prompt"]
        if len(f) >= 9:                                   # conversation cache fields
            self.last.update(drafts_accepted=int(f[6]), drafts_offered=int(f[7]), reused=int(f[8]))
        if len(f) >= 11:                                  # decode hit rate
            self.last.update(hits=int(f[9]), lookups=int(f[10]))
        if len(f) >= 13:                                  # decode lookups read from the expert file
            self.last.update(file_reads=int(f[12]))
        if len(f) >= 15:                                  # prompt tokens actually read
            self.last.update(prompt_read=int(f[14]))
        if len(f) >= 16:                                  # experts read over PCIe
            self.last.update(offloaded=int(f[15]))
        if len(f) >= 17:                                  # decode windows of this run
            self.last.update(windows=int(f[16]))
        if len(f) >= 18:                                  # the run's net prompt read: RESUME to the read's end
            read_ms, read_n = float(f[17]), self.last["prompt_read"]
            self.last.update(read_ms=read_ms, read_n=read_n)
            prior_ms, prior_n = self.net_read or (0.0, 0)
            self.net_read = prior_ms + read_ms, prior_n + read_n
        if len(f) >= 22:                                  # what the decode windows waited for, in ms of decode_ms
            self.last.update(waits=[float(x) for x in f[18:22]])
        if REQUEST_LINES:
            self._echo_request()

    def _echo_request(self) -> None:
        """--request-lines: one stdout line for the request the last DONE ended."""
        d = self.last
        read, gen = d.get("prompt_read", 0), d["generated"]
        print("[server] request prompt %d cached %d output %d prompt_read %.0f ms total %.0f ms prefill %.1f tok/s "
              "decode %.1f tok/s" % (d["prompt_tokens"], d.get("reused", 0), gen, d["prompt_ms"],
                                     d["prompt_ms"] + d["decode_ms"],
                                     1000.0 * read / d["prompt_ms"] if d["prompt_ms"] > 0 else 0.0,
                                     1000.0 * gen / d["decode_ms"] if d["decode_ms"] > 0 else 0.0), flush=True)

    @staticmethod
    def sampling_keys(sampling: dict) -> str:
        """The GEN line's sampling keys, each value as sent (the handler refused what is out of range,
        config.checked_sampling); a field left out is not sent.  A temperature of 0 is greedy, as an absent one;
        penalties that change nothing (repetition 1, frequency and presence 0) are not sent."""
        keys = " clip=1" if sampling.get(CLIP_KEY) else ""
        t = sampling.get("temperature")
        if _number(t) and float(t) > 0.0:
            keys += f" temperature={float(t)!r}"
        tp = sampling.get("top_p")
        if _number(tp):
            keys += f" top_p={float(tp)!r}"
        tk = sampling.get("top_k")
        if _number(tk) and tk == int(tk):
            keys += f" top_k={int(tk)}"
        mp = sampling.get("min_p")
        if _number(mp):
            keys += f" min_p={float(mp)!r}"
        rp = sampling.get("repetition_penalty")
        rp_on = _number(rp) and float(rp) != 1.0
        pf = sampling.get("frequency_penalty")
        pf_on = _number(pf) and float(pf) != 0.0
        pp = sampling.get("presence_penalty")
        pp_on = _number(pp) and float(pp) != 0.0
        if rp_on:
            keys += f" penalty_repeat={float(rp)!r}"
        if pf_on:
            keys += f" penalty_freq={float(pf)!r}"
        if pp_on:
            keys += f" penalty_present={float(pp)!r}"
        if rp_on or pf_on or pp_on:
            # the window the penalties count over: the request's, else llama.cpp's default
            pln = sampling.get("penalty_last_n")
            keys += f" penalty_last_n={int(pln) if _number(pln) else PENALTY_LAST_N_DEFAULT}"
        tt = sampling.get("thinking_temperature")
        tc = sampling.get("think_close")
        if _number(tt) and valid_think_close(tc) and float(tt) >= 0.0 and tc >= 0:
            keys += f" think_temp={float(tt)!r} think_close={int(tc)}"
            seq = sampling.get("think_close_seq")
            if valid_think_close_seq(seq):
                keys += f" think_close_seq={seq}"
        seed = sampling.get("seed")
        if _number(seed) and seed == int(seed):
            keys += f" seed={int(seed)}"
        # the horde/koboldcpp filters and the dynamic temperature + smoothing (the engine refuses a list
        # filter or a dynamic temperature on the wide path; config.checked_sampling validates the ranges)
        z = sampling.get("tfs")
        if _number(z) and 0.0 < float(z) < 1.0:
            keys += f" tfs={float(z)!r}"
        ty = sampling.get("typical")
        if _number(ty) and 0.0 < float(ty) < 1.0:
            keys += f" typ={float(ty)!r}"
        ta = sampling.get("top_a")
        if _number(ta) and float(ta) > 0.0:
            keys += f" top_a={float(ta)!r}"
        xp = sampling.get("xtc_probability")
        if _number(xp) and float(xp) > 0.0:
            keys += f" xtc_p={float(xp)!r}"
            xt = sampling.get("xtc_threshold")
            if _number(xt) and float(xt) > 0.0:
                keys += f" xtc_t={float(xt)!r}"
        lo, hi = sampling.get("dynatemp_min"), sampling.get("dynatemp_max")
        if _number(lo) and _number(hi) and float(lo) != float(hi):
            keys += f" dyna_lo={float(lo)!r} dyna_hi={float(hi)!r}"
            ex = sampling.get("dynatemp_exponent")
            if _number(ex) and float(ex) > 0.0:
                keys += f" dyna_exp={float(ex)!r}"
        sf = sampling.get("smoothing_factor")
        if _number(sf) and float(sf) > 0.0:
            keys += f" sm_f={float(sf)!r}"
            sc = sampling.get("smoothing_curve")
            if _number(sc):
                keys += f" sm_c={float(sc)!r}"
        # relaxed_drafting: this request's --relaxed-drafting threshold, 0 or false for exact sampling
        rd = sampling.get("relaxed_drafting")
        if rd is False:
            keys += " relax=0"
        elif _number(rd):
            keys += f" relax={float(rd)!r}"
        # focus: the strength of the loaded steering file for this request (XOLOTL_STEER), 0 or false for none
        focus = sampling.get("focus")
        if isinstance(focus, bool):
            keys += f" steer={int(focus)}"
        elif _number(focus):
            keys += f" steer={float(focus)!r}"
        gram = grammar_key(sampling.get(GRAMMAR_KEY))
        gp = gprompt_key(sampling.get(GPROMPT_KEY)) if gram else ""
        reply = sampling.get(REPLY_KEY)
        rk = f" reply={int(reply)}" if _number(reply) and int(reply) > 0 else ""   # the ids past it are the reply so far
        sf_mode = sampling.get("script_filter")
        sfk = f" script_filter={sf_mode}" if sf_mode in ("off", "auto", "ban-cjk", "ban-latin") else ""
        out = keys + ProcessEngine.projection_key(sampling) + bias_key(sampling.get(BIAS_KEY)) \
            + gram + gp + rk + sfk + logprobs_key(sampling.get(LOGPROBS_KEY))
        if "\r" in out or "\n" in out or "\0" in out:
            raise ValueError("engine sampling keys must not contain line breaks or NUL bytes")
        return out

    @staticmethod
    def projection_key(sampling: dict) -> str:
        """`cvec=0|1` key for the speed-projection control vector (ignored by engines without one)."""
        on = sampling.get("experimental_speed_projection")
        return f" cvec={int(on)}" if isinstance(on, bool) else ""

    def _silent(self, what: str, run: EngineRun) -> EngineSilent:
        """Kill an engine that lost step with the server so the next request restarts it."""
        self._mark_silent(run)
        self._kill_silent(run.proc)
        return EngineSilent(f"{what}; the server ended the engine")

    def _mark_silent(self, run=None) -> None:
        run = self._run if run is None else run
        run.silent_note = "the engine and the server lost step (engine_silence_s, 0 = wait forever)"
        run.ended = True

    @staticmethod
    def _kill_silent(proc) -> None:
        try:
            proc.kill()
            proc.wait(timeout=20)                       # restart()/close() handles one still exiting
        except (OSError, AttributeError, subprocess.TimeoutExpired):
            pass

    def reap(self) -> None:
        """Close the child of an engine that already ended (a retirement, a stall, a crash): it may still be
        releasing GPU/RAM, and the load path's free-VRAM check would otherwise blame another program and
        keep rejecting the restart that cleans it up. The child is kept for death_note: close() clears
        self.proc, which would turn a crash's exit status into "no exit status"."""
        if self.proc is not None:
            with self.sleep_lock:
                if self.proc is not None and not self.alive():
                    self._reaped = self.proc             # its returncode survives the close
                    self.close()

    def get_slot_drafts(self) -> dict:
        """A thread-safe flat snapshot of the slot drafts ({slot: (accepted, offered, time)}) for telemetry readers.
        Under `_slot_drafts_lock` when this instance has one; instances built via `__new__` copy unlocked."""
        lock = getattr(self, "_slot_drafts_lock", None)
        if lock is not None:
            with lock:
                return dict(self.slot_drafts)
        return dict(self.slot_drafts)

    def close(self):
        """End the engine: QUIT, then terminate, then kill, 20 s each; EngineStuck if it still runs."""
        with self.sleep_lock:
            self._close()

    def _close(self):
        proc = self.proc
        if proc is None:
            return
        wlock = self._wlock()
        if self.asleep:                          # its GPU state back first: QUIT runs CUDA calls
            self.asleep = False
            if suspend.resume(proc.pid) is not None:   # it cannot run, so QUIT would never be answered
                try:
                    proc.kill()
                    proc.wait(timeout=20)
                except (OSError, subprocess.TimeoutExpired):
                    pass
        exited = proc.poll() is not None
        stdin_closed = False
        try:
            if not exited:
                try:
                    with wlock:
                        stdin = getattr(proc, "stdin", None)
                        if stdin is None:
                            raise ValueError("engine stdin is closed")
                        stdin.write("QUIT\n")
                        stdin.flush()
                        if hasattr(stdin, "close"):
                            stdin.close()            # the engine must see EOF before shutdown
                            stdin_closed = True
                    proc.wait(timeout=self.quit_s)
                except (OSError, ValueError, subprocess.TimeoutExpired):
                    try:
                        proc.terminate()
                    except OSError:
                        # On Windows, TerminateProcess raises PermissionError (WinError 5) when a child is already
                        # stuck in ExitProcess (STATUS_PROCESS_IS_TERMINATING) or exited concurrently; still wait.
                        pass
                    proc.wait(timeout=20)
        except (subprocess.TimeoutExpired, OSError):
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=20)
            except (subprocess.TimeoutExpired, OSError):
                pass
        finally:
            if proc is not None and not exited:
                exited = proc.poll() is not None
            if exited:
                self._run.release(stdin_closed)
                with self.slot_cv:
                    if self.proc is proc:
                        self.proc = None
                        self.ended = True
                self.progress, self.last, self.conversation, self.conversation_totals = None, {}, {}, None
        if not exited and self.proc is proc:
            raise EngineStuck("the engine is still releasing GPU/RAM; retry unloading after it exits")
