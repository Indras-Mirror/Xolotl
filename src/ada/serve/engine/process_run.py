"""Transport and output state owned by one launch of the resident engine."""
import queue
import subprocess
import threading
import time

from serve.engine.console import LINES as CONSOLE_LINES, ConsoleLines
from serve.engine.process_control import slot_progress
from serve.engine.process_lines import AUTO_FLAGS, PreemptClock, conversation_facts, engine_line, info_facts, log_unparsed


# Engine lines for an unrecoverable verifier: the process may stay alive and print DONE, but must take no more requests.
FATAL_PREFIXES = ("ERR verify: timed out at layer ", "ERR verify batch: timed out at layer ",
                  "ERR verify: an earlier window never finished", "ERR verify batch: an earlier window never finished")


class EngineRun:
    """The reader holds only this run, even if a new child starts before the old pipe closes."""

    def __init__(self, *, ended: bool):
        self.proc = self.log = self.pump = self.err_pump = None
        self.wlock = threading.Lock()
        self._cleanup = threading.Lock()
        self._finished = set()
        self._retired = None
        self.ended = ended
        self.silent_note = self.last_err = None
        self.info = {}
        self.load_status = {}
        self.conversation = {}
        self.conversation_totals = None
        self.console = ConsoleLines()
        self.preempts = PreemptClock()
        self.slot_q = []
        self.lines: queue.Queue = queue.Queue()
        self.prompt_q: queue.Queue = queue.Queue()      # the engine's answers to held prompts
        self.trace_q: queue.Queue = queue.Queue()       # the flight recorder's TRACE answers, never a reply line
        self.cache_q: queue.Queue = queue.Queue()       # the CACHE CLEAR answers, never a reply line
        self.live_to = None                             # who gets the live conversation's LIVE lines; None at the end
        self.slot_ends = 0                              # BDONE lines so far: a request that got BWAIT waits for the next
        self.batch_progress = 0.0                       # batch replies can advance while a slot or admission waits

    def note_load(self, status: dict) -> None:
        self.load_status = status

    def start_reader(self, target, *args):
        """The last reader out closes any pipes still in use when shutdown stopped waiting."""
        def read():
            try:
                target(*args)
            finally:
                with self._cleanup:
                    self._finished.add(threading.current_thread())
                    if self._retired is not None:
                        self._close_outputs(self._retired)

        thread = threading.Thread(target=read, name=target.__name__, daemon=True)
        thread.start()
        return thread

    def release(self, stdin_closed=False):
        """A reader can outlive a killed child. Never close a stream under a blocked reader."""
        for thread in (self.pump, self.err_pump):
            if thread is not None:
                thread.join(timeout=2)
        if not stdin_closed:
            with self.wlock:
                self._close(getattr(self.proc, "stdin", None))
        with self._cleanup:
            self._close_outputs(self.proc)

    def _close_outputs(self, proc):
        # A reader in its finally block is still alive but has finished using the streams.
        if any(t is not None and t not in self._finished and t.is_alive() for t in (self.pump, self.err_pump)):
            self._retired = proc
            return
        self._retired = None
        self._close(getattr(proc, "stdout", None))
        self._close(getattr(proc, "stderr", None))
        if self.log not in (None, subprocess.DEVNULL):
            self._close(self.log)
            self.log = None

    @staticmethod
    def _close(stream):
        if hasattr(stream, "close"):
            try:
                stream.close()
            except (OSError, ValueError):
                pass

    def read_output(self, proc, slot_cv):
        lines, log = self.lines, self.log
        slot_q, prompt_q, trace_q, cache_q = self.slot_q, self.prompt_q, self.trace_q, self.cache_q
        line = None
        try:
            for line in proc.stdout:
                line = engine_line(line)
                log_unparsed(line, log)
                if line.startswith(AUTO_FLAGS):             # printed once, before READY; never a reply line
                    continue
                if line.startswith("INFO "):                # a fact the engine updates as it runs; never a reply line
                    facts = info_facts(line)
                    self.info.update(facts)
                    if "preempted" in facts:            # the batch scheduler's line: slots preempted from now on
                        self.preempts.note(facts["preempted"])
                    continue
                if line.startswith(CONSOLE_LINES):          # the console's figures (STATS); never a reply line
                    self.console.feed(line)
                    continue
                if line.startswith("CONV "):                # the conversation cache's figures; never a reply line
                    facts = conversation_facts(line)
                    self.conversation = {**self.conversation, **facts}
                    if "restored" in facts:
                        ct = dict(self.conversation_totals or {"restores": 0, "restored_tokens": 0, "restored_ms": 0.0})
                        ct["restores"] += 1
                        ct["restored_tokens"] += int(facts["restored"])
                        ct["restored_ms"] += float(facts.get("restored_ms") or 0.0)
                        self.conversation_totals = ct
                    continue
                if line.startswith("TRACE "):               # the flight recorder's answer; never a reply line
                    trace_q.put(line)
                    continue
                if line.startswith("CACHE "):               # the answer to CACHE CLEAR; never a reply line
                    cache_q.put(line)
                    continue
                if line.startswith("LIVE "):                # of the live conversation; never a reply line
                    if (to := self.live_to) is not None:
                        to(line)
                    continue
                if line.startswith(FATAL_PREFIXES):         # before batch routing
                    self.silent_note = "unrecoverable verification failure: " + line[4:].strip()
                    self.ended = True
                    try:
                        proc.terminate()
                    except OSError:
                        pass
                    break                                   # publish EOF, never the trailing DONE
                if line.startswith("PROMPT "):              # the answer to a held prompt, for whoever sent it
                    prompt_q.put(line)
                    continue
                if slot_q and slot_progress(line):
                    # only a real slot window (BT with tokens) or a completion (BDONE) is shared progress; BP and an
                    # empty BT are not, so a waiting request cannot be kept alive by them
                    self.batch_progress = time.monotonic()
                if line.startswith(("BT ", "BP ", "BDONE ")) and slot_q:   # a batch slot's own lines (BT <slot> <id> [<id> ..])
                    try:
                        slot_q[int(line.split()[1])].put(line)
                        if line.startswith("BDONE "):       # a request that waits for KV room asks again
                            with slot_cv:
                                self.slot_ends += 1
                                slot_cv.notify_all()
                        continue
                    except (IndexError, ValueError):
                        pass
                lines.put(line)
        except (OSError, ValueError):                       # pipe closed under us (killed or closed)
            pass
        finally:
            self.ended = True                           # output closed: it is gone
            if line and line.startswith("ERR"):         # why it exited, when no request read it
                self.last_err = line[4:].strip()
            lines.put(None)
            prompt_q.put(None)
            trace_q.put(None)
            cache_q.put(None)
            if (to := self.live_to) is not None:
                to(None)
            for q in slot_q:
                q.put(None)
