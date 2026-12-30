"""The engine's stdout lines: the facts they carry, the pumps that read them, and a request's ERR text."""
from __future__ import annotations

import io
import threading
import time

from serve.engine.console import LINES as CONSOLE_LINES
from serve.engine.errors import EngineError, KvRoomRefused, split_err
from serve.prompt import ContextOverflow, kv_room_error
from serve.util.console import tagged
from serve.util.loglevel import STAMP_FORMAT
from serve.engine.progress import server_line


def conversation_facts(line: str) -> dict:
    """The facts of a `CONV` line (`CONV parked=N bytes=N evictions=N refused=N[ locked_mib=N lock_skipped_mib=N][
    refused_*][ not_stored=N yield_short=N][ restored=N restored_ms=X][ disk_*]`): the cache's figures after a park or,
    with restored and restored_ms, after a restore; what the page-lock got and what it left skipped; the park path's
    decisions under their own names; the disk tier's own figures, when it is on, as the `disk_*` keys."""
    facts = {}
    for kv in line.split()[1:]:
        k, _, v = kv.partition("=")
        try:
            facts[k] = float(v) if k.endswith("_ms") else int(v)
        except ValueError:
            pass
    return facts


def engine_line(line: str) -> str:
    """Drop the `\r` a text-mode stream puts before a line's final `\n`; the line keeps its `\n`."""
    return line[:-2] + "\n" if line.endswith("\r\n") else line


def info_facts(line: str) -> dict:
    """The key=value facts of an `INFO` line, integers as ints."""
    facts = {}
    for kv in line.split()[1:]:
        k, _, v = kv.partition("=")
        facts[k] = int(v) if v.lstrip("-").isdigit() else v
    return facts


class PreemptClock:
    """Slot-seconds spent preempted, from the engine's `INFO running=N preempted=N ...` lines: each line says how many
    slots sit preempted (their cells in RAM, waiting for KV room) from then on, so the time to the next line counts that
    many times. The open stretch counts up to the moment it is read."""

    def __init__(self, clock=time.monotonic):
        self.clock, self.lock = clock, threading.Lock()
        self.n, self.since, self.total = 0, None, 0.0

    def note(self, preempted: int) -> None:
        with self.lock:
            now = self.clock()
            if self.since is not None:
                self.total += self.n * (now - self.since)
            self.n, self.since = max(0, int(preempted)), now

    def seconds(self) -> float:
        with self.lock:
            return self.total + (self.n * (self.clock() - self.since) if self.since is not None else 0.0)


def info_kv_rooms(line: str) -> list:
    """(target, bytes, tokens) of each `kv_room=<target>:<bytes>:<tokens>` word of an `INFO` line."""
    rooms = []
    for word in line.split()[1:]:
        k, _, v = word.partition("=")
        f = v.split(":")
        if k == "kv_room" and len(f) == 3 and f[0] and f[1].isdigit() and f[2].isdigit():
            rooms.append((f[0], int(f[1]), int(f[2])))
    return rooms


AUTO_FLAGS = "auto flags: "
# the console's names: short ones, and `resident` is only the experts held in RAM, not the model
AUTO_NAMES = {"peer-exclusive": "peer-excl", "pool-workers": "pool", "resident": "ram-experts"}


def relay_auto_flags(line: str) -> bool:
    """Print the engine's auto-picked flags as a server line; False when the line is not that line."""
    if not line.startswith(AUTO_FLAGS):
        return False
    pairs = []
    for item in line.rstrip("\n")[len(AUTO_FLAGS):].split(", "):
        name, _, value = item.partition(" ")
        pairs.append(f"{AUTO_NAMES.get(name, name)}={value.replace(' ', '')}" if value else name)
    server_line(tagged("auto", " ".join(pairs)))
    return True


# First words of the stdout lines the server reads (or knowingly ignores); any other line is the engine talking to
# its log, such as a device-side trap message.
PROTOCOL_LINES = (AUTO_FLAGS, "INFO ", "CONV ", "READY", "T ", "P ", "PP ", "PL ", "PT ", "RESUME ", "REUSED ", "DONE", "ERR",
                  "PROMPT ", "PMATCH ", "BADM ", "BWAIT ", "BT ", "BP ", "BDONE ", "YIELDED ", "VRAM ", "TRIM ", "TRACE ", "CACHE ", "ENC ", "VIDEO ",
                  "LIVE ") + CONSOLE_LINES


def log_unparsed(line: str, log) -> None:
    """Write an engine stdout line the server does not parse to the engine log, as it came."""
    if line.startswith(PROTOCOL_LINES) or not line.strip() or not hasattr(log, "write"):
        return
    try:
        log.write(line if line.endswith("\n") else line + "\n")
        log.flush()
    except (OSError, ValueError):                       # the log is gone (the engine is being replaced)
        pass


def frame_pipes(proc, stderr_pipe: bool) -> None:
    """Frame a child's pipes on `\n` alone, both directions: the text-mode default for a pipe writes `\r\n` on
    Windows, and ends a line at a `\r` that belongs to the line rather than ending it.  Only Popen's own text
    wrappers carry that default; a stream the caller made is left as it is."""
    if isinstance(proc.stdin, io.TextIOWrapper):
        proc.stdin.reconfigure(newline="\n", write_through=True, line_buffering=True)
    if isinstance(proc.stdout, io.TextIOWrapper):
        proc.stdout.reconfigure(newline="\n")
    if stderr_pipe and isinstance(proc.stderr, io.TextIOWrapper):
        proc.stderr.reconfigure(newline="\n")


def pump_lines(stream, sink) -> None:
    """Pass each line of a child's pipe to `sink` until it closes."""
    try:
        for line in stream:
            sink(engine_line(line))
    except (OSError, ValueError):
        pass
    finally:
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


def stamped_writer(log):
    """The sink that writes each engine stderr line to `log` after the local time it arrived, `MM-DD HH:MM:SS `."""
    def write(line: str) -> None:
        try:
            log.write(time.strftime(STAMP_FORMAT) + line)
            log.flush()
        except (OSError, ValueError):                   # the log is gone (the engine is being replaced)
            pass
    return write


# Engine ERR texts that are the request's fault (a 400); any other ERR of a request is an engine failure (a 500).
REQUEST_ERRS = ("focus: ", "prompt (", "bad request:", "sampling ", "logit_bias:", "grammar:", "ppl:",
                "a token id is outside the vocabulary", "this engine was started without --vision",
                "the prompt cannot end in an image")


def request_err(err: str, shown: str | None = None) -> ValueError:
    """The exception for a request's ERR text, raised with `shown` when given: ValueError when the request caused it,
    else EngineError. A prompt the KV pool cannot back is a KvRoomRefused, worded as the API words a prompt over the
    context on every path (a slot's admission has no text prompt to explain it)."""
    code, fields, message = split_err(err)
    if code == "context_kv_room":
        return KvRoomRefused(shown if shown is not None else str(kv_room_error(message)))
    if code == "context_overflow" and {"prompt", "context", "max_new"} <= fields.keys():
        return ContextOverflow(message if shown is None else shown, prompt=fields["prompt"],
                               context=fields["context"], max_new=fields["max_new"])
    if code == "context_no_room" and {"prompt", "context"} <= fields.keys():
        return ContextOverflow(message if shown is None else shown, prompt=fields["prompt"], context=fields["context"])
    return (ValueError if message.startswith(REQUEST_ERRS) else EngineError)(message if shown is None else shown)
