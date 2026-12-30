"""Loading and unloading the model, the VRAM reserve, parking, sleep and wake."""
from __future__ import annotations

import ctypes
import subprocess
import threading
import time

from serve.engine.errors import EngineDied, EngineStartError, EngineStuck, GpuBusy, WakeBlocked
from serve.util import vram
from serve.api.grammar import grammar_spec, unenforced
from serve.config import more_samplers_on
from serve.service_core import Outcome, RamShort


class ServiceLoad:
    """Service's model lifecycle: load, unload, the VRAM reserve, park, sleep, wake and the idle timers."""

    def _vision_down(self) -> bool:
        return self.vision is not None and hasattr(self.vision, "alive") and not self.vision.alive()

    def free_vram_mib(self) -> int | None:
        """Free VRAM on the first GPU from NVML; None when unreadable (nothing is then refused)."""
        try:
            from serve.util.telemetry import _Nvml
            nv = _Nvml(int(getattr(self, "gpu_index", 0) or 0))
            if not nv.ok():
                return None
            m = nv.Mem()
            if nv.lib.nvmlDeviceGetMemoryInfo(nv.dev, ctypes.byref(m)) != 0:
                return None
            return int(m.free >> 20)
        except Exception:
            return None

    def stop(self):
        """Shutdown has begun: a request still in flight no longer restarts the engine."""
        self.stopping.set()

    def load_progress(self) -> dict | None:
        """The running load: {"kind": "weights" | "wake", and for weights "percent", "gib"} from the engine's log, else None."""
        if not self.loading:
            return None
        return {"kind": self.load_kind, **((getattr(self.engine, "load_status", None) or {}) if self.load_kind == "weights" else {})}

    def start_load(self) -> None:
        """Load the model in the background at start. The HTTP server is already up and requests wait on the same
        fifo as for any load; a failed start is kept for them and ends the server."""
        def run():
            self.booting = True
            try:
                self.load()
            except (EngineDied, EngineStuck, GpuBusy):
                pass                                    # kept in boot_error by ensure_loaded
            finally:
                self.booting = False
                self.loading = False
        self.load_kind, self.loading = "weights", True      # from the first poll, not from when the thread gets the fifo
        threading.Thread(target=run, daemon=True).start()

    def ensure_loaded(self):
        """Start the engine if it is not running, after the before_load hook and VRAM check. Caller holds fifo."""
        if self.external_sleep:
            raise GpuBusy("the model was put to sleep externally; POST /wake before using it")
        if self.boot_error is not None:
            raise EngineStartError(str(self.boot_error), self.boot_error.log)
        if self.loaded() and not self._vision_down() and getattr(self.engine, "asleep", False) is not True:
            return
        self.load_kind = "wake" if getattr(self.engine, "asleep", False) is True else "weights"
        self.loading = True
        try:
            self._ensure_loaded()
            if self.on_loaded is not None:
                self.on_loaded()
            # A cold load can outlast the idle timeout. Refresh it before releasing the fifo.
            self.last_request_at = time.time()
        except (EngineDied, EngineStuck, GpuBusy) as e:
            if self.booting:                            # the requests queued behind it get this, not a second try
                self.boot_error = e if isinstance(e, EngineStartError) else EngineStartError(str(e))
            raise
        finally:
            self.loading = False

    def _ensure_loaded(self):
        if self.stopping.is_set():
            raise EngineDied("the server is stopping")
        woke = getattr(self.engine, "asleep", False) is not True or self._wake()
        if self.loaded():
            if self._vision_down():
                print("[server] restarting the vision encoder", flush=True)
                self.vision.restart()
            return
        if self.before_load:
            cmd = self.before_load
            print(f"[server] before_load: {cmd if isinstance(cmd, str) else ' '.join(map(str, cmd))}", flush=True)
            try:
                subprocess.run(cmd, shell=isinstance(cmd, str), timeout=120, stdin=subprocess.DEVNULL)
            except (OSError, subprocess.SubprocessError) as e:
                print(f"[server] warning: before_load command failed ({e}), loading anyway", flush=True)
        reap = getattr(self.engine, "reap", None)
        if callable(reap):
            # an engine that ended (retired on an encode timeout, silent, crashed) may still have a child
            # releasing GPU/RAM: reap it now, or the free-VRAM check below would blame "another program" and
            # keep rejecting the very restart that cleans it up
            reap()   # EngineStuck here means it is genuinely still exiting: the honest answer
        if self.min_free_vram_mib:
            free = self.free_vram_mib()
            deadline = time.time() + 15                 # memory just released elsewhere may take a moment
            while free is not None and free < self.min_free_vram_mib and time.time() < deadline:
                time.sleep(0.5)
                free = self.free_vram_mib()
            if free is not None and free < self.min_free_vram_mib:
                held = vram.holders([int(getattr(self, "gpu_index", 0) or 0)])
                raise GpuBusy(f"the GPU is in use by another program: {free} MiB of VRAM free, the model needs "
                              f"{self.min_free_vram_mib} (min_free_vram_mib)" + (f"; held by {held}" if held else "") +
                              " - it stays unloaded until that is free")
        if self._vision_down():                         # first: a GPU encoder takes its VRAM before the engine sizes its cache
            print("[server] restarting the vision encoder", flush=True)
            self.vision.restart()
        if self.stopping.is_set():                      # shutdown began while the hook or the VRAM wait ran
            raise EngineDied("the server is stopping")
        again = bool(getattr(self.engine, "known_ctx", 0))   # a first load says nothing: the load bars do
        if not again or not woke:                            # (nor the load after a failed wake: _wake said it)
            pass
        elif getattr(self.engine, "unloaded", False):
            print("[server] loading the model again", flush=True)
        else:
            note = self.engine.death_note() if hasattr(self.engine, "death_note") else ""
            if not note:
                code = self.engine.exit_code() if hasattr(self.engine, "exit_code") else None
                note = f"the engine stopped (exit code {code})"
            log = getattr(self.engine, "log_path", None)
            print(f"[server] warning: {note}, restarting it{', log ' + log if log else ''}", flush=True)
        try:
            tries = 1 if self.booting else self.start_tries   # the start-up load tries once
            self.engine.restart(tries=tries) if tries else self.engine.restart()
        except EngineStartError as e:                   # a line, not a traceback; the router does not print it again
            print(f"[server] error: {self.model} did not load: {e}", flush=True)
            if e.log:
                print(f"[server] engine log: {e.log}", flush=True)
            e.shown = True
            raise
        if again:
            print("[server] engine running again", flush=True)
        if self.vram_reserve is not None and hasattr(self.engine, "vram"):   # reapply the last reserve
            try:
                self.engine.vram(self.vram_reserve)
            except (ValueError, EngineDied) as e:
                print(f"[server] warning: VRAM reserve of {self.vram_reserve} MiB not applied ({e})", flush=True)

    def vram(self, reserve_mib: int | None) -> dict:
        """POST /v1/vram: keep `reserve_mib` of VRAM free (None: the starting reserve). Applied now when no request
        runs; otherwise queued ({"status": "pending"}), replacing an earlier queued one, and applied when the running
        requests have finished: requests arriving meanwhile wait, so a steady load cannot hold it off. Needs
        --vram-elastic; an unloaded engine applies it on load."""
        if not hasattr(self.engine, "vram"):
            raise ValueError("this engine cannot resize its VRAM use")
        mine = {"reserve_mib": reserve_mib}
        with self.vram_cv:
            replaced = self.vram_queued is not None
            self.vram_queued = mine
        out = self._apply_vram(0)
        if out is not None:
            return out
        with self.vram_cv:
            if self.vram_queued is None:                # the worker got there first
                if "error" in mine:
                    raise mine["error"]
                if "result" in mine:
                    return mine["result"]
                if self.stopping.is_set():
                    raise EngineDied("the server is stopping")
                return {"status": "ok", **(self.vram_applied or {})}
            if self.vram_worker is None:
                self.vram_worker = threading.Thread(target=self._vram_worker, daemon=True)
                self.vram_worker.start()
            return {"status": "pending", "reserve_mib": self.vram_queued["reserve_mib"], "replaced": replaced}

    def _apply_vram(self, wait: float) -> dict | None:
        """Apply the queued resize if the turn and the control lines come free within `wait` seconds and no request
        runs; None otherwise. ValueError carries the engine's refusal."""
        def take(lock):
            return lock.acquire(timeout=wait) if wait else lock.acquire(blocking=False)
        if not take(self.fifo):
            return None
        # parallel requests do not hold the fifo, so take the control lines too: none is admitted meanwhile
        ctl = getattr(self.engine, "ctl", None) if getattr(self.engine, "batch", 0) else None
        if ctl is not None and not take(ctl):
            self.fifo.release()
            return None
        job = None
        out = None
        err = None
        try:
            with self.status_lock:
                if self.live_reqs or self.status.get("busy"):
                    return None
            with self.vram_cv:
                job = self.vram_queued
            if job is None:
                return None
            reserve_mib = job["reserve_mib"]
            if not self.loaded():
                self.vram_reserve = reserve_mib
                out = {"status": "not loaded", "reserve_mib": reserve_mib, "note": "applied when the model loads"}
            elif getattr(self.engine, "asleep", False) is True:   # its process is suspended: a command would never be read
                self.vram_reserve = reserve_mib
                out = {"status": "asleep", "reserve_mib": reserve_mib, "note": "applied when the model wakes"}
            else:
                got = self.engine.vram(reserve_mib)
                self.vram_reserve = reserve_mib
                cache = f"expert cache {got['expert_cache_mib']} of {got.get('expert_cache_full_mib')} MiB " \
                    if got.get("expert_cache_mib") is not None else ""
                print(f"[server] vram: {got.get('vram_free_mib')} MiB free, {cache}({got.get('expert_slots')} experts)",
                      flush=True)
                out = {"status": "ok", **got}
            with self.vram_cv:
                self.vram_applied = {"reserve_mib": reserve_mib, "at": int(time.time())}
                self.vram_error = None
            return out
        except Exception as exc:
            err = exc
            raise
        finally:
            if ctl is not None:
                ctl.release()
            self.fifo.release()
            if job is not None:
                with self.vram_cv:
                    if err is not None:
                        job["error"] = err
                        self.vram_error = str(err)
                    elif out is not None:
                        job["result"] = out
                    if self.vram_queued is job:         # a newer one stays queued
                        self.vram_queued = None
                    self.vram_cv.notify_all()

    def _vram_worker(self) -> None:
        """Apply queued resizes at the first gap: the running requests finish, new ones wait (see `_vram_gate`)."""
        try:
            while not self.stopping.is_set():
                with self.vram_cv:
                    if self.vram_queued is None:
                        self.vram_worker = None
                        return
                try:
                    if self._apply_vram(0.2) is None:
                        time.sleep(0.05)
                except (ValueError, EngineDied) as e:
                    with self.vram_cv:
                        self.vram_error = str(e)
                    print(f"[server] warning: queued VRAM reserve not applied ({e})", flush=True)
        finally:
            with self.vram_cv:
                self.vram_worker = None
                if self.stopping.is_set():
                    self.vram_queued = None
                self.vram_cv.notify_all()

    def vram_state(self) -> dict:
        """The queued and the last applied resize, for /v1/status."""
        with self.vram_cv:
            return {"pending": dict(self.vram_queued) if self.vram_queued is not None else None,
                    "applied": dict(self.vram_applied) if self.vram_applied else None, "error": self.vram_error}

    def trim(self, wait: float = 2.0) -> dict:
        """POST /v1/trim: the engine moves its parked and live conversations to the disk tier and gives back the RAM
        it can without a reload. Runs between requests only; with one running the engine trims itself when RAM runs
        low, so this reports busy instead of queueing."""
        if not hasattr(self.engine, "trim"):
            raise ValueError("this engine cannot trim its memory")
        if not self.loaded():
            return {"status": "not loaded"}
        if getattr(self.engine, "asleep", False) is True:
            return {"status": "asleep"}
        busy = {"status": "busy", "note": "a request is running; the engine trims itself if RAM runs low"}
        if not self.fifo.acquire(timeout=wait):
            return busy
        ctl = getattr(self.engine, "ctl", None) if getattr(self.engine, "batch", 0) else None
        if ctl is not None and not ctl.acquire(timeout=wait):
            self.fifo.release()
            return busy
        try:
            with self.status_lock:
                if self.live_reqs or self.status.get("busy"):
                    return busy
            got = self.engine.trim()
            print(f"[server] trim: {got.get('before_mib')} -> {got.get('after_mib')} MiB free", flush=True)
            return {"status": "ok", **got}
        finally:
            if ctl is not None:
                ctl.release()
            self.fifo.release()

    def trace(self) -> dict:
        """POST /v1/trace: a flight recorder dump of the running engine (--trace-ring), also while a request
        decodes."""
        if not hasattr(self.engine, "trace"):
            raise ValueError("this engine cannot dump a trace")
        return self.engine.trace()

    def clear_cache(self) -> dict:
        """POST /v1/cache/clear: the running engine empties its conversation cache (RAM and disk tier). ValueError when
        there is no engine to ask: not loaded, asleep, or one that cannot."""
        if not self.loaded():
            raise ValueError("the model is not loaded: the cache is emptied in the running engine")
        if getattr(self.engine, "asleep", False) is True:
            raise ValueError("the model is asleep: wake it first")
        if not hasattr(self.engine, "clear_cache"):
            raise ValueError("this engine has no conversation cache")
        return self.engine.clear_cache()

    def _say_died(self, e: Exception) -> None:
        """Print the server-window line for an engine that ended mid-request."""
        note = self.engine.death_note() if hasattr(self.engine, "death_note") else ""
        log = getattr(self.engine, "log_path", None)
        if note and note in str(e):
            why = str(e)
        else:
            why = f"{e}: {note}" if note else str(e)
        print(f"[server] warning: {why} (the next request restarts it{', log ' + log if log else ''})", flush=True)

    def require_more_samplers(self, req: dict) -> None:
        """A sampler --more-samplers did not turn on is refused rather than served without it."""
        on = more_samplers_on(req)
        if on and not self.more_samplers:
            raise ValueError(", ".join(on) + ": start the server with --more-samplers on")

    def require_grammar(self, response_format) -> None:
        """A JSON response format the engine would not enforce is refused rather than silently served as free text."""
        if unenforced(self.grammar, response_format):
            raise ValueError("response_format json_schema and json_object (structured output) need grammar enabled "
                             "on this server; start it without --no-grammar, or send strict: true")

    def grammar_for(self, tools, tool_choice, raw_tools, response_format, parallel: bool = True) -> dict | None:
        """The engine request's `grammar` value (api.grammar.grammar_spec); None when the engine cannot take it."""
        if not self.grammar_engine:
            return None
        return grammar_spec(self.grammar, tools, tool_choice, raw_tools, response_format, parallel)

    def load(self):
        """Start the engine if unloaded (POST /load and every generation request); may raise GpuBusy."""
        # keeps the idle thread from unloading before this request starts
        self.last_request_at = time.time()
        if not self.external_sleep and self.loaded() and not self._vision_down() and getattr(self.engine, "asleep", False) is not True:
            return
        with self.fifo:
            self.ensure_loaded()

    def wait_load(self):
        """Hold the caller until a running load or wake ends, on the same fifo as a request; raises the load's error."""
        if self.loading:
            self.load()

    def swap_out(self):
        """End the engine for another model's turn: no request runs (the router drained them). A sleeping engine gets
        its GPU state back for its exit, without refilling its caches."""
        with self.fifo:
            if hasattr(self.engine, "unload"):
                self.engine.unload()
            if self.vision is not None and hasattr(self.vision, "unload"):
                self.vision.unload()

    def park(self, fits) -> str:
        """End this model's turn by sleeping its engine, state kept in RAM, its sidecar encoder (if any) ended; see
        `sleep` for the answers. The router calls it between requests."""
        out = self.sleep(fits=fits)
        if out == "asleep" and self.vision is not None and hasattr(self.vision, "unload"):
            self.vision.unload()
        return out

    def _gpu_state_mib(self) -> int | None:
        """The GPU memory this engine's process holds: what the driver moves into RAM when it sleeps."""
        pid = getattr(getattr(self.engine, "proc", None), "pid", None)
        return vram.process_mib(pid) if pid else None

    def park_need_mib(self) -> int | None:
        """The RAM this engine would hold asleep, before it sleeps: its own memory and its GPU state."""
        own, state = self.engine.held_mib(), self._gpu_state_mib()
        return None if own is None or state is None else own + state

    def held_mib(self) -> int | None:
        """The RAM a sleeping engine holds: its process's own memory, which by then includes the GPU state the driver
        moved there."""
        return self.engine.held_mib()

    def evict(self):
        """End a parked engine without waking it: its VRAM is another model's now."""
        with self.fifo:
            self.engine.discard()
            if self.vision is not None and hasattr(self.vision, "unload"):
                self.vision.unload()

    def _wake(self) -> bool:
        """Wake a sleeping engine (caller holds fifo). False: the wake failed and the engine was ended, so the caller
        loads it again at once, with no wait; the one line here says so."""
        t = time.time()
        try:
            self.engine.wake(vram_check=self._wake_vram_check)
        except WakeBlocked as e:                        # nothing was touched: it stays asleep until the memory is free
            print(f"[server] error: the model cannot wake: {e}", flush=True)
            raise GpuBusy(f"the model cannot wake: {e}") from None
        except (ValueError, EngineDied) as e:
            log = getattr(self.engine, "log_path", None)
            print(f"[server] warning: waking the model failed ({e}); loading it again now{', log ' + log if log else ''}",
                  flush=True)
            return False
        print(f"[server] model awake in {time.time() - t:.1f} s (driver restore {self.engine.restore_s:.1f} s)",
              flush=True)
        if self.vram_reserve is not None and hasattr(self.engine, "vram"):   # a POST /v1/vram that came while it slept
            try:
                self.engine.vram(self.vram_reserve)
            except (ValueError, EngineDied) as e:
                print(f"[server] warning: VRAM reserve of {self.vram_reserve} MiB not applied ({e})", flush=True)
        return True

    WAKE_VRAM_WAIT_S = 15.0                              # for memory just released elsewhere

    def _wake_vram_check(self, parked: dict[int, int] | None) -> str | None:
        """Whether the VRAM a sleeping engine's state needs is free again on each card; None if so (or unknown), else who
        holds it. The driver restores the state at its old addresses, so each card's memory has to be there as it was: a
        restore into a card someone else filled fails halfway, and the state is then lost."""
        if not parked:
            return None
        deadline = time.time() + self.WAKE_VRAM_WAIT_S
        while True:
            short = {}
            for g, need in parked.items():
                free = vram.free_mib(g)
                if free is not None and free < need:
                    short[g] = (need, free)
            if not short:
                return None
            if time.time() >= deadline:
                held = vram.holders(list(short))
                what = "; ".join(f"GPU {g} needs {n} MiB and has {f} MiB free" for g, (n, f) in short.items())
                return what + (f"; held by {held}" if held else "") + " - the model stays asleep until that is free"
            time.sleep(0.5)

    sleep_refused_at = None                              # the request an idle sleep was last refused after
    SLEEP_RAM_MARGIN_MIB = 8192                          # RAM left free once the GPU state is in host memory

    def sleep(self, idle_for: float | None = None, fits=None, external: bool = False) -> str:
        """Put the engine to sleep between requests: its VRAM released, its process and RAM state kept, the next
        request wakes it unless `external` holds it until POST /wake. `fits()` replaces the RAM check (it says why the state may not be held, None if it may).
        "asleep", "not loaded", "busy", "no ram" or "unsupported"."""
        if not hasattr(self.engine, "sleep") or not self.engine.can_sleep():
            return Outcome("unsupported", "this engine cannot sleep")
        if self.stopping.is_set():                      # shutdown: the engine is being ended, not put to sleep
            return Outcome("busy", "the server is shutting down")
        if not self.fifo.acquire(blocking=False):
            return Outcome("busy", "the engine is in use")
        ctl = getattr(self.engine, "ctl", None) if getattr(self.engine, "batch", 0) else None
        if ctl is not None and not ctl.acquire(blocking=False):
            self.fifo.release()
            return Outcome("busy", "the engine's batch control lines are in use")
        try:
            if not self.engine.alive():
                return "not loaded"
            if getattr(self.engine, "asleep", False) is True:
                if external:
                    self.external_sleep = True
                    if self.vision is not None and hasattr(self.vision, "unload"):
                        self.vision.unload()
                return "asleep"
            with self.status_lock:
                if self.live_reqs or self.live_place.locked() or self.status.get("busy") or self.status.get("queued"):
                    return Outcome("busy", "a request is running or queued")
            if idle_for is not None and time.time() - (self.last_request_at or self.started_at) < idle_for:
                return Outcome("busy", f"not idle for {idle_for:g} s yet")
            # an idle sleep the engine refused is tried again after the next request, not on every round
            if idle_for is not None and self.sleep_refused_at == (self.last_request_at or self.started_at):
                return Outcome("unsupported", "the engine refused an idle sleep after the last request")
            t = time.time()
            try:
                self.engine.sleep(ram_check=fits or self._sleep_fits)
            except ValueError as e:
                if idle_for is not None:
                    self.sleep_refused_at = self.last_request_at or self.started_at
                no_ram = isinstance(e, RamShort) or "RAM" in str(e)
                hint = ""
                if idle_for is not None and no_ram:
                    hint = (f". Idle unload is configured for {self.idle_unload_s:g} s of inactivity"
                            if self.idle_unload_s else ". Set --idle-unload to release VRAM without keeping the model in RAM")
                print(f"[server] warning: the model stays awake ({e}){hint}", flush=True)
                if no_ram:
                    return Outcome("no ram", "the GPU state would not fit in RAM" if isinstance(e, RamShort) else str(e),
                                   **getattr(e, "fields", {}))
                return Outcome("unsupported", str(e))
            if external:
                self.external_sleep = True
                if self.vision is not None and hasattr(self.vision, "unload"):
                    self.vision.unload()
            next_action = "POST /wake reclaims it" if external else "the next request wakes it"
            print(f"[server] model asleep{f' after {idle_for:.0f} s idle' if idle_for else ''} in {time.time() - t:.1f} s: "
                  f"its VRAM is free, {next_action}", flush=True)
            return "asleep"
        finally:
            if ctl is not None:
                ctl.release()
            self.fifo.release()

    def wake(self) -> str:
        """Explicitly reclaim the GPU. A failed wake leaves automatic loads blocked."""
        if self.stopping.is_set() or not self.fifo.acquire(blocking=False):
            return "busy"
        held = self.external_sleep
        try:
            self.external_sleep = False
            self.ensure_loaded()
            self.last_request_at = time.time()
            return "awake"
        except Exception:
            self.external_sleep = held
            raise
        finally:
            self.fifo.release()

    def used_vram_mib(self) -> int | None:
        """VRAM in use on the engine's GPUs from NVML (every process on them); None when unreadable."""
        try:
            from serve.util.telemetry import _Nvml
            total = 0
            for i in getattr(self, "gpu_indices", None) or [int(getattr(self, "gpu_index", 0) or 0)]:
                nv = _Nvml(int(i))
                if not nv.ok():
                    return None
                m = nv.Mem()
                if nv.lib.nvmlDeviceGetMemoryInfo(nv.dev, ctypes.byref(m)) != 0:
                    return None
                total += int(m.used >> 20)
            return total
        except Exception:
            return None

    def start_idle_sleep(self, announce: bool = True, name: str | None = None):
        """Put the model to sleep after idle_sleep_s; `announce` prints the line, naming `name` when given."""
        if not self.idle_sleep_s or not hasattr(self.engine, "sleep"):
            return
        if not self.engine.can_sleep():
            print("[server] warning: idle sleep is not available here (the driver cannot suspend a process); "
                  "use idle_unload", flush=True)
            return
        if announce:
            print(f"[server] {name or 'model'} sleeps after {self.idle_sleep_s:g} s idle", flush=True)

        def loop():
            while True:
                time.sleep(max(1.0, min(30.0, self.idle_sleep_s / 4)))
                try:
                    self.sleep(idle_for=self.idle_sleep_s)
                except EngineDied as e:                 # the next request starts it again
                    print(f"[server] warning: idle sleep failed ({e})", flush=True)
        threading.Thread(target=loop, daemon=True).start()

    def unload(self, idle_for: float | None = None) -> str:
        """Stop the engine between requests: "unloaded", "not loaded", "busy" or "unsupported"."""
        if not hasattr(self.engine, "unload"):
            return "unsupported"
        if not self.fifo.acquire(blocking=False):
            return "busy"
        ctl = getattr(self.engine, "ctl", None) if getattr(self.engine, "batch", 0) else None
        if ctl is not None and not ctl.acquire(blocking=False):
            self.fifo.release()
            return "busy"
        try:
            if not self.engine.alive():
                return "not loaded"
            with self.status_lock:
                if self.live_reqs or self.live_place.locked() or self.status.get("busy") or self.status.get("queued"):
                    return "busy"
            if idle_for is not None and time.time() - (self.last_request_at or self.started_at) < idle_for:
                return "busy"
            if self.external_sleep and getattr(self.engine, "asleep", False) is True:
                self.engine.discard()                    # its VRAM may now belong to another process
            else:
                self.engine.unload()
            if self.vision is not None and hasattr(self.vision, "unload"):
                self.vision.unload()
            print(f"[server] model unloaded{f' after {idle_for:.0f} s idle' if idle_for else ''}, the next request loads it", flush=True)
            return "unloaded"
        finally:
            if ctl is not None:
                ctl.release()
            self.fifo.release()

    def start_idle_unload(self, unloader=None):
        """Unload the model after idle_unload_s; `unloader(idle_for=...)` defaults to `self.unload`."""
        if not self.idle_unload_s or not hasattr(self.engine, "unload"):
            return
        print(f"[server] model unloads after {self.idle_unload_s} s idle", flush=True)
        unload = unloader or self.unload

        def loop():
            while not self.stopping.is_set():
                time.sleep(max(1.0, min(30.0, self.idle_unload_s / 4)))
                if self.stopping.is_set():
                    return
                try:
                    unload(idle_for=self.idle_unload_s)
                except EngineStuck as e:                # retried next turn
                    print(f"[server] warning: idle unload failed ({e})", flush=True)
        threading.Thread(target=loop, daemon=True).start()
