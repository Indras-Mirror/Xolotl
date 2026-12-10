"""local (Indra's Mirror): the voice sidecar - ASR (and later TTS) as a server Strata owns.

Voice duplex needs speech models the LLM engine does not carry: an ASR (audio -> text) and, for spoken
answers, a TTS.  They are small (a 0.6-0.8B decoder plus a ~0.2B audio encoder) but they are separate
weights, so running them as always-on servers means two more processes fighting the LLM for VRAM.

Instead this mirrors the lazy image encoder (`Vision` + `Service.start_lazy_vision`): Strata starts the
audio server on the first request that needs it and stops it again after `lazy_idle_s`, so

  * one place (`Service`) schedules the GPU: before the child starts the elastic expert cache is shrunk to
    leave room, and after it stops the cache grows back to the load reserve;
  * the audio model is HOT-SWAPPABLE with the LLM - its GGUF stays in the OS page cache between stops, so
    the next start is fast;
  * the child is MODEL-AGNOSTIC: it is any OpenAI-compatible audio server (llama-server with an audio
    mmproj for ASR, an audio.cpp/omnivoice server for TTS), named only by `cmd`/`args` in the config.

This module is deliberately self-contained (no `serve.server` import, which would be a cycle): Strata
imports it, not the other way round.
"""
from __future__ import annotations

import subprocess
import threading
import time
import urllib.error
import urllib.request

# A short probe: a healthy local audio server answers /health at once; if it does not, it is not up yet.
HEALTH_TIMEOUT_S = 2.0
# How long a single forwarded request may take (a long clip on a busy card is still bounded).
FORWARD_TIMEOUT_S = 120.0
# Loopback-only opener: never route 127.0.0.1 sidecar traffic through HTTP_PROXY / ALL_PROXY.
_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class VoiceServer:
    """One lazily-started audio server (ASR or TTS).  `ensure()` brings it up; `stop()` takes it down."""

    def __init__(self, kind: str, cfg: dict, log=None):
        self.kind = kind                                    # "asr" | "tts", for messages only
        self.cmd = cfg["cmd"]
        self.args = [str(a) for a in cfg.get("args", [])]
        self.port = int(cfg.get("port", 5110 if kind == "asr" else 5210))
        self.health_path = str(cfg.get("health", "/health"))
        # the child's own route for the forwarded path, when it differs (llama-server speaks at /tts, not
        # /v1/audio/speech; the OpenAI body's input / voice / response_format are the same keys)
        self.path = str(cfg["path"]) if cfg.get("path") else None
        self.start_timeout_s = float(cfg.get("start_timeout_s", 120))
        self.reserve_mib = int(cfg.get("lazy_reserve_mib", 1800))   # VRAM the child needs, freed before it starts
        self.proc = None
        self.stopped = True
        self.lock = threading.Lock()                        # serializes ensure() starts
        self._state_lock = threading.Lock()                 # leaf lock for proc/stopped/starting/in_flight/last_used
        self._starting = False
        self._in_flight = 0
        self.last_used = 0.0
        self.on_start = None                               # set by Service.start_lazy_voice (shrinks the cache)
        self._log = log

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def _alive_locked(self) -> bool:
        return self.proc is not None and not self.stopped and self.proc.poll() is None

    def alive(self) -> bool:
        with self._state_lock:
            return self._alive_locked()

    @staticmethod
    def _terminate_proc(proc) -> None:
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=5)
                except Exception:
                    pass

    def ensure(self) -> str:
        """Start the child if it is down and wait for its health check.  Returns the base URL.
        Raises RuntimeError if it cannot be made healthy.  The lock is held across the start so two
        requests cannot both spawn it (a second request is rare - Strata serves one turn at a time)."""
        with self.lock:
            with self._state_lock:
                if self._alive_locked():
                    self.last_used = time.time()
                    return self.base_url
                self._starting = True
            try:
                if self.on_start is not None:
                    try:
                        self.on_start()
                    except Exception as e:                  # the cache shrink is best-effort, never fatal
                        self._say(f"could not make room for the {self.kind} server ({e}); starting it anyway")
                args = [self.cmd, *[a.format(port=self.port) for a in self.args]]
                self._say(f"starting the {self.kind} server on port {self.port} (lazy)")
                try:
                    proc = subprocess.Popen(                # noqa: S603 - the command comes from the config
                        args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                        stderr=self._log or subprocess.DEVNULL, text=True)
                except OSError as e:
                    with self._state_lock:
                        self.proc = None
                        self.stopped = True
                    raise RuntimeError(f"the {self.kind} server could not start: {e}") from None
                with self._state_lock:
                    self.proc = proc
                    self.stopped = False
                    # the start counts as use: until the caller's touch() after ensure(), last_used was 0 (or the last
                    # idle stop), so an idle-loop tick landing during a slow cold start stopped the child under the
                    # request that started it (seen: HTTP 000 on the first transcription; the audio path holds no FIFO)
                    self.last_used = time.time()
                try:
                    self._wait_healthy()
                except BaseException:
                    with self._state_lock:
                        dead, self.proc, self.stopped = self.proc, None, True
                    self._terminate_proc(dead)              # do not leave a half-started child behind
                    raise
                with self._state_lock:
                    self.last_used = time.time()
                    self._starting = False
                self._say(f"the {self.kind} server is up on port {self.port}")
                return self.base_url
            finally:
                with self._state_lock:
                    self._starting = False

    def _wait_healthy(self) -> None:
        deadline = time.time() + self.start_timeout_s
        while time.time() < deadline:
            if not self.alive():
                raise RuntimeError(f"the {self.kind} server exited during startup")
            if self._healthy():
                return
            time.sleep(min(0.5, max(0.0, deadline - time.time())))
        if not self.alive():
            raise RuntimeError(f"the {self.kind} server exited during startup")
        raise RuntimeError(f"the {self.kind} server did not answer {self.health_path} in {self.start_timeout_s:.0f} s")

    def _healthy(self) -> bool:
        try:
            with _LOCAL_OPENER.open(self.base_url + self.health_path, timeout=HEALTH_TIMEOUT_S) as r:  # noqa: S310
                return r.status == 200
        except urllib.error.HTTPError as e:
            e.close()
            return False
        except Exception:
            return False

    def touch(self) -> None:
        with self._state_lock:
            self.last_used = time.time()

    def is_idle(self, idle_s: float) -> bool:
        with self._state_lock:
            return (self._alive_locked() and not self._starting and self._in_flight == 0
                    and time.time() - self.last_used >= idle_s)

    def stop_if_idle(self, idle_s: float) -> bool:
        """Atomically stop the child only if it is alive, not starting, has no in-flight forward(), and has been
        idle for at least `idle_s` seconds.  Returns True iff this call stopped it."""
        with self._state_lock:
            if (not self._alive_locked() or self._starting or self._in_flight > 0
                    or time.time() - self.last_used < idle_s):
                return False
            proc, self.proc, self.stopped = self.proc, None, True
        self._terminate_proc(proc)
        return True

    def stop(self) -> None:
        """Stop the child (its VRAM goes back; its GGUF stays in the page cache for the next start)."""
        with self._state_lock:
            proc, self.proc, self.stopped = self.proc, None, True
        self._terminate_proc(proc)

    def forward(self, path: str, body: bytes, content_type: str, timeout: float = FORWARD_TIMEOUT_S):
        """POST `body` to the child at `path`; return (status, bytes, content_type).  Never raises on an
        HTTP error status - the child's own error body is passed back to the caller."""
        with self._state_lock:
            self._in_flight += 1
            self.last_used = time.time()
        try:
            req = urllib.request.Request(self.base_url + (self.path or path), data=body, method="POST")  # noqa: S310
            if content_type:
                req.add_header("Content-Type", content_type)
            try:
                with _LOCAL_OPENER.open(req, timeout=timeout) as r:  # noqa: S310
                    return r.status, r.read(), r.headers.get("Content-Type", "application/json")
            except urllib.error.HTTPError as e:
                try:
                    return e.code, e.read(), e.headers.get("Content-Type", "application/json")
                finally:
                    e.close()
        finally:
            with self._state_lock:
                self._in_flight = max(0, self._in_flight - 1)
                self.last_used = time.time()

    def _say(self, message: str) -> None:
        print(f"[strata] {message}", flush=True)


def _service_asleep(service) -> bool:
    asleep = getattr(service, "_asleep", None)
    return bool(asleep()) if callable(asleep) else False


def _engine_elastic(service) -> bool:
    # asked on each shrink/regrow, not once at startup: the engine's INFO (vram_elastic=0|1) is only populated
    # once it is loaded and can change across reloads (mirrors Service.start_lazy_vision)
    info = getattr(service.engine, "info", {}) or {}
    return hasattr(service.engine, "vram") and bool(info.get("vram_elastic", True))


def _sweep_idle_voice(service, servers: dict, idle_s: float) -> list[str]:
    """Run one idle-stop pass over `servers`.  Returns the names stopped in this pass."""
    stopped_names = []
    for name, v in servers.items():
        try:
            if not v.is_idle(idle_s):
                continue
            if not service.fifo.acquire(timeout=1.0):   # a request is running: the next turn
                continue
            try:
                if not v.stop_if_idle(idle_s):
                    continue
                stopped_names.append(name)
                others_alive = any(other is not v and other.alive() for other in servers.values())
                if others_alive:
                    print(f"[strata] lazy voice: {name} server stopped after {idle_s:.0f} s idle "
                          "(keeping VRAM reserved while another voice server is running)", flush=True)
                elif _engine_elastic(service) and service.loaded() and not _service_asleep(service):
                    out = service.engine.vram(service.vram_reserve)
                    print(f"[strata] lazy voice: {name} server stopped after {idle_s:.0f} s idle; "
                          f"expert cache grown back ({out.get('expert_slots')} slots)", flush=True)
                else:
                    print(f"[strata] lazy voice: {name} server stopped after {idle_s:.0f} s idle", flush=True)
            finally:
                service.fifo.release()
        except Exception as e:                          # the thread keeps running
            print(f"[strata] lazy voice ({name}): {e}", flush=True)
    return stopped_names


def start_lazy_voice(service, servers: dict, idle_s: float, *, start_thread: bool = True) -> None:
    """Wire the lazy start/stop for every voice server in `servers` (mirrors start_lazy_vision).

    `service` is the Strata Service: it supplies `.fifo` (so a child is stopped between turns, never
    mid-request), `.loaded()`, and the elastic-cache calls `.engine.vram(mib)` / `.vram_reserve`."""
    if not servers:
        return

    for name, v in servers.items():
        reserve = v.reserve_mib

        def make_room(reserve=reserve, name=name):
            if not _engine_elastic(service) or not service.loaded() or _service_asleep(service):
                return
            if not service.fifo.acquire(timeout=1.0):   # Engine.vram writes to stdin/stdout; never race a turn
                print(f"[strata] lazy voice ({name}): engine is busy; starting without shrinking the cache",
                      flush=True)
                return
            try:
                if not _engine_elastic(service) or not service.loaded() or _service_asleep(service):
                    return
                out = service.engine.vram(reserve)
                print(f"[strata] lazy voice ({name}): expert cache shrunk ({out.get('expert_slots')} slots, "
                      f"{out.get('vram_free_mib')} MiB free)", flush=True)
            except Exception as e:
                print(f"[strata] lazy voice ({name}): could not shrink the cache ({e}); starting anyway", flush=True)
            finally:
                service.fifo.release()
        v.on_start = make_room

    wanted = ", ".join(sorted(servers))
    print(f"[strata] lazy voice ({wanted}): started with the first request, stopped after {idle_s:.0f} s idle",
          flush=True)

    def loop():
        while True:
            time.sleep(max(1.0, min(15.0, idle_s / 4)))
            _sweep_idle_voice(service, servers, idle_s)

    if start_thread:
        threading.Thread(target=loop, daemon=True, name="strata-lazy-voice").start()
