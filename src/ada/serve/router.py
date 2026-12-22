"""Router: up to `max_loaded` models loaded at once (one by default), each with one or more Services.

A swap ends the engine processes of the models that must make room and starts the next model's. A model makes room when
the newcomer needs one of its cards (two models never share a card), or when the count is full: then the least recently
used idle one goes. A request holds a turn from before its model is used until its reply ends. Turns follow one rule, so
mixed traffic cannot starve or thrash:
  * A request for a loaded model goes at once while no waiting request needs that model gone. Once one does, later
    arrivals for it queue behind that request.
  * The first queued request whose model is not loaded decides the next swap. It starts when the models it ends have
    finished their running requests.
  * A loaded model takes all the requests queued for it at that moment, in one batch.
  * A failed load fails that batch with the load's error and the queue moves on; the next request for it tries again.
With one model loaded at a time, every waiting request for another model needs the loaded one gone, so a request waits
whenever another does.

`max_queue` caps the requests waiting (QueueFull, a 429) and `queue_timeout` how long one waits (QueueTimeout, a 503).

With a model cache (`model-cache-mib`) a model swapped away from is not ended but put to sleep, its state kept in RAM
(`park`), and waking it for its next turn takes the place of a load. The cache's budget, the least recently used going
first, and the RAM floor decide what stays parked; whatever cannot stay is ended and the console says so.
"""
from __future__ import annotations

import collections
import hashlib
import threading
import time

from serve.engine.errors import (EngineDied, EngineStartError, EngineStuck, GpuBusy, ModelUnavailable, QueueFull,
                                 QueueTimeout, ServerPaused, ServerStarting)
from serve.live import LiveRequests
from serve.parking import ModelCache
from serve.prometheus import Peaks, note_peaks
from serve.router_status import RouterStatus
from serve.service_core import Outcome
from serve.service_sleep import available_ram_mib
from serve.startup import FAILED, READY, REGISTER_WAIT_S, STARTING
from serve.util.console import tagged

WAITING, GRANTED, FAILED, LEFT = "waiting", "granted", "failed", "left"
PARK_BUSY_WAIT_S = 3.0      # a model's last request may still be closing its books when its turn ends
GUARD_BEAT_S = 2.0          # how often the RAM floor is checked while models are parked


POOL_SESSION_LIMIT = 1024
POOL_PREFIX_LIMIT = 16
POOL_PREFIX_CHARS = 4096


def prefix_length(prompt: str, previous: str) -> int:
    """Find the shared prefix, ignoring short incidental matches."""
    if prompt == previous:
        return len(prompt)
    low, high = 32, min(len(prompt), len(previous))
    if high < low or not previous.startswith(prompt[:low]):
        return 0
    while low < high:
        middle = (low + high + 1) // 2
        if previous.startswith(prompt[:middle]):
            low = middle
        else:
            high = middle - 1
    return low


def gib(mib: int) -> str:
    return f"{mib / 1024:.1f} GiB"


class Turn:
    """A request's place: waiting in the queue, then granted until it leaves. A preload holds nothing once granted."""
    __slots__ = ("svc", "state", "error", "holds", "at", "replica", "generation", "session", "prefix")

    def __init__(self, svc, holds: bool = True, *, generation: bool = False, session: bytes | None = None, prefix: str = ""):
        self.svc, self.holds, self.state, self.error, self.at = svc, holds, WAITING, None, time.time()
        self.replica, self.generation, self.session = svc, generation, session
        self.prefix = prefix[:POOL_PREFIX_CHARS]


def load_failure(name: str, e: Exception) -> Exception:
    """The error a waiting request gets for a failed load: the kind the API maps to its status, naming the model."""
    text = f"{name} did not load: {e}"
    if isinstance(e, EngineStartError):
        return EngineStartError(text, e.log)
    return (type(e) if isinstance(e, (GpuBusy, EngineStuck)) else EngineDied)(text)


class Router(RouterStatus):
    def __init__(self, services: list, cache_mib: int = 0, ram_floor_mib: int = 0, shared=None, registry=None, *, pools=None,
                 max_loaded: int = 1, max_queue: int = 0, queue_timeout: float = 0, pool_spread: bool = False):
        """`cache_mib` is the model cache's budget (0: off); `ram_floor_mib` the available RAM under which the least
        recently used parked model is ended. With a `registry` the services come later, one `add_service` each, while
        `shared` (the settings every model shares) is all the router has; without one the first service holds them.
        `max_loaded` is the most models loaded at once; `max_queue` the most requests waiting and `queue_timeout`
        the longest one waits (0: no limit)."""
        self.max_loaded, self.max_queue, self.queue_timeout = max_loaded, max_queue, queue_timeout
        self.refused = {"full": 0, "timeout": 0}        # requests the queue limits answered, since start
        self.active: collections.OrderedDict = collections.OrderedDict()   # the loaded models, least recently used first
        self.busy = collections.Counter()               # each model's granted requests that have not left
        self.slept: list = []                           # the models externally parked; no automatic turns until wake
        self.services = list(services)
        self.pools = pools or {}
        self.pool_spread = pool_spread
        self.engines = [r for s in self.services for r in self.replicas_for(s)]
        self.primary = {r: s for s, replicas in self.pools.items() for r in replicas}
        self.in_flight = collections.Counter()
        self.pool_sessions = collections.defaultdict(collections.OrderedDict)
        self.pool_session_cursors = collections.defaultdict(int)
        self.pool_prefixes = collections.defaultdict(lambda: collections.deque(maxlen=POOL_PREFIX_LIMIT))
        self.cache = ModelCache(cache_mib) if cache_mib else None
        self.ram_floor_mib = ram_floor_mib
        self.park_lock = threading.RLock()              # the cache's books and the engines it ends
        self.registry = registry                        # the models still to register, or None when all are here
        self.shared = shared if shared is not None else self.services[0]   # key, hosts, image sources, logs
        self._front = self.services[0] if self.services else None   # stands in for the model shown while none is loaded
        if len(self.services) == 1 and not self.pools:
            self.active[self._front] = None
        self.created = time.time()
        self.cv = threading.Condition()
        self.queue: collections.deque[Turn] = collections.deque()
        self.running = 0                                # granted requests that have not left
        self.swap = None                                # the swap under way: {"svc", "from", "victims", "phase", "since"}
        self._unloading = None                          # active service being unloaded; holds its new turns and swaps
        self._sleep_control = False                     # reject arrivals during an external ownership transition
        self.paused = False                             # POST /pause: new requests are refused until POST /wake
        self._pause_generation = 0
        self.swaps = 0                                  # swaps done since start
        self.errors: dict[int, str] = {}                # id(service) -> its last load's failure, until one succeeds
        self.stopping = False
        self.worker = None
        self.live = LiveRequests()                      # the running requests, for answer now
        self.peaks = Peaks()                            # each model's high-water marks since start, for /metrics

    def replicas_for(self, svc):
        return self.pools.get(svc, (svc,))

    @property
    def current(self):
        """The most recently used loaded model, or None."""
        return next(reversed(self.active), None)

    @current.setter
    def current(self, svc) -> None:
        self.active.clear()
        if svc is not None:
            self.active[svc] = None

    @property
    def external_sleep(self):
        """The model an external owner parked last (the one the status routes show), or None."""
        return self.slept[-1] if self.slept else None

    def loaded_models(self) -> list:
        """The loaded models, least recently used first."""
        with self.cv:
            return list(self.active)

    def cards(self, svc) -> frozenset:
        """The cards a model uses: every replica's engine cards and its numbered vision sidecar's."""
        return frozenset(i for r in self.replicas_for(svc)
                         for i in [*(getattr(r, "gpu_indices", None) or [int(getattr(r, "gpu_index", 0) or 0)]),
                                   *([r.vision_card] if getattr(r, "vision_card", None) is not None else [])])

    def _victims(self, svc) -> list:
        """The loaded models that end before `svc` loads: every one on a card it needs, then while the count is full
        the least recently used idle ones (a busy one when none is idle, which then drains). Caller holds the lock."""
        need = self.cards(svc)
        out = [s for s in self.active if s is not svc and self.cards(s) & need]
        rest = [s for s in self.active if s is not svc and s not in out]
        over = len(rest) + 1 - self.max_loaded
        if over > 0:
            out += ([s for s in rest if not self.busy[s]] + [s for s in rest if self.busy[s]])[:over]
        return out

    def _held_back(self, svc) -> bool:
        """Whether turns for `svc` wait rather than go: it is not loaded, being unloaded or swapped out, or the first
        waiting request for a model not loaded, queued before any of its own, needs it gone. Caller holds the lock."""
        if svc not in self.active or self._unloading is svc:
            return True
        if self.swap is not None and svc in self.swap["victims"]:
            return True
        for turn in self.queue:
            if turn.svc is svc:                         # its own waiting request is ahead of any swap
                return False
            if turn.svc not in self.active:
                return svc in self._victims(turn.svc)
        return False

    def load(self, svc) -> None:
        for replica in self.replicas_for(svc):
            replica.load()

    @property
    def front(self):
        """The first model, shown while none is loaded; ServerStarting before one is registered."""
        if self._front is None:
            raise ServerStarting(self.starting_text())
        return self._front

    @property
    def multi(self) -> bool:
        return max(len(self.services), len(self.registry.slots) if self.registry else 0) > 1

    @property
    def registering(self) -> bool:
        return self.registry is not None and not self.registry.done

    def starting_text(self) -> str:
        status = self.registry.status() if self.registry else {"checked": 0, "total": 0}
        return f"the server is starting: {status['checked']} of {status['total']} models checked; try again shortly"

    def add_service(self, svc, index: int, replicas=()) -> None:
        """Register the model of slot `index`: from now on requests are served by it."""
        with self.cv:
            if replicas:
                self.pools[svc] = replicas
                self.primary.update((r, svc) for r in replicas)
            self.engines.extend(self.replicas_for(svc))
            self.services.append(svc)
            if self._front is None:
                self._front = svc
            if not self.multi and svc not in self.pools:
                self.current = svc
        self.registry.ready(index, svc)

    def set_cache(self, cache_mib: int, ram_floor_mib: int) -> None:
        """The model cache of a router whose models came after its start."""
        self.cache = ModelCache(cache_mib) if cache_mib else None
        self.ram_floor_mib = ram_floor_mib

    def await_model(self, name) -> None:
        """Hold a request for `name` until that model is registered, at most REGISTER_WAIT_S: ServerStarting (a 503
        with Retry-After) when it is not by then, ModelUnavailable when its checks failed."""
        if self.registry is None or (self.registry.done and self.registry.slot_for(name) is None):
            return
        outcome, slot = self.registry.wait(name, REGISTER_WAIT_S)
        if outcome == FAILED:
            raise ModelUnavailable(f"{slot.name} did not start: {slot.error}")
        if outcome == STARTING:
            raise ServerStarting(self.starting_text())

    def service_for(self, name) -> object | None:
        """The service answering to `name`: a listed name or a model file's name. A request that names no model goes to
        the only one configured; with several configured it names nothing and the request is the caller's 404."""
        if name is None:
            return None if self.multi else self.front
        if isinstance(name, str):
            for svc in self.services:
                if name in svc.served_names():
                    return svc
        return None

    def shown(self):
        """The status routes show a swap target, an externally held model, the current model, or the first."""
        with self.cv:
            target = self.swap["svc"] if self.swap else self.external_sleep or self.current
        return target or self.front

    def models(self) -> list[dict]:
        """What /v1/models lists: every configured model, loaded or not; while the server registers them, the ones
        not registered yet (or refused) come from the config alone."""
        if self.registry is not None:
            return [self._row(slot.svc) if slot.state == READY else self.registry.placeholder(slot, self.created)
                    for slot in list(self.registry.slots)]
        return [self._row(svc) for svc in self.services]

    def _row(self, svc) -> dict:
        model = svc.model_entry()
        if svc in self.pools and any(r.loading for r in self.pools[svc]):
            model["status"] = {"value": "loading"}
        elif svc in self.pools and any(r.loaded() for r in self.pools[svc]):
            model["status"] = {"value": "loaded"}
        why = self.errors.get(id(svc))
        if why and model["status"]["value"] == "unloaded":
            model["status"] = {"value": "failed", "error": why}
        if self.cache is not None:
            with self.park_lock:
                held = [self.cache.held_mib(r) for r in self.replicas_for(svc) if r in self.cache]
                model["parked_mib"] = sum(held) if held else None
        if self.max_loaded > 1:                         # each loaded model's own load: its requests granted and waiting
            with self.cv:
                model["running"] = self.busy[svc]
                model["queued"] = sum(t.holds for t in self.queue if t.svc is svc)
        return model

    def starting_frame(self) -> dict:
        """What the page shows before any model is registered: the configured models and how far their checks are."""
        return {"live": {"state": "starting"}, "engine": {}, "history": {}, "requests": [], "slots": [],
                "models": self.models(), "swap": None, "startup": self.registry.status()}

    def swap_status(self) -> dict | None:
        """The swap under way, for /metrics and /health."""
        with self.cv:
            s = self.swap
            if not s:
                return None
            return {"from": s["from"], "to": s["svc"].model, "phase": s["phase"],
                    "elapsed_s": round(time.time() - s["since"], 1), "waiting": len(self.queue)}

    def extra_fields(self) -> dict:
        """What the status routes add for the settings that change the router: the loaded models, least recently used
        first, with several allowed at once; the queue limits and the requests they answered, with a limit set; the
        paused state, while the server is paused."""
        out = {}
        if self.max_loaded > 1:
            out["loaded_models"] = [s.model for s in self.loaded_models()]
        if self.max_queue or self.queue_timeout:
            with self.cv:
                out["queue_limits"] = {"max": self.max_queue or None, "timeout_s": self.queue_timeout or None,
                                       "waiting": sum(t.holds for t in self.queue), "refused": dict(self.refused)}
        if self.paused:
            out["paused"] = True
        return out

    def join(self, svc, *, generation: bool = False, session: str | None = None, prefix: str = "") -> Turn:
        """Take a turn for a model. Select the generation replica when the turn is granted."""
        key = hashlib.blake2b(session.encode("utf-8", "surrogatepass"), digest_size=16).digest() if (
            session and svc in self.pools) else None
        turn = Turn(svc, generation=generation, session=key, prefix=prefix)
        with self.cv:
            if self.stopping:
                turn.state, turn.error = FAILED, EngineDied("the server is stopping")
            elif self.paused:
                turn.state, turn.error = FAILED, ServerPaused("the server is paused; POST /wake to serve requests again")
            elif self.slept or self._sleep_control:
                turn.state, turn.error = FAILED, GpuBusy("GPU control is held; POST /wake before using the model")
            elif not self._held_back(svc) and not any(t.svc is svc for t in self.queue):
                self._grant(turn)
            elif self.max_queue and sum(t.holds for t in self.queue) >= self.max_queue:
                self.refused["full"] += 1
                turn.state, turn.error = FAILED, QueueFull(
                    f"{self.max_queue} requests are waiting already (max-queue); try again shortly")
                print(tagged("queue", f"full: {svc.model} refused, {self.max_queue} waiting (max-queue)"), flush=True)
            else:
                self.queue.append(turn)
                self._start_worker()
                self.cv.notify_all()
        return turn

    def preload(self, svc) -> None:
        """Load `svc` through the queue, with no request behind it."""
        with self.cv:
            if self.paused:
                raise ServerPaused("the server is paused; POST /wake before loading a model")
            if self.slept or self._sleep_control:
                raise GpuBusy("GPU control is held; POST /wake before loading a model")
            self.queue.append(Turn(svc, holds=False))
            self._start_worker()
            self.cv.notify_all()

    def wait(self, turn: Turn, timeout: float | None) -> bool:
        """Whether `turn` is granted after up to `timeout` seconds; raises the load's error when it failed."""
        with self.cv:
            self.cv.wait_for(lambda: turn.state != WAITING, timeout)
            if turn.state == FAILED:
                raise turn.error
            return turn.state == GRANTED

    def poll_s(self, turn: Turn, poll_s: float) -> float:
        """How long a waiting request sleeps before it looks again: `poll_s`, or less when its queue time ends sooner."""
        if not self.queue_timeout:
            return poll_s
        return max(0.0, min(poll_s, turn.at + self.queue_timeout - time.time()))

    def check_timeout(self, turn: Turn) -> None:
        """QueueTimeout once `turn` has waited `queue_timeout`; it leaves the queue then. A turn granted meanwhile goes on."""
        if not self.queue_timeout or time.time() - turn.at < self.queue_timeout:
            return
        with self.cv:
            if turn.state != WAITING:
                return
            self.queue.remove(turn)
            turn.state = LEFT
            self.refused["timeout"] += 1
            self.cv.notify_all()
        print(tagged("queue", f"timeout: {turn.svc.model} waited {self.queue_timeout:g} s (queue-timeout), answered 503"),
              flush=True)
        raise QueueTimeout(f"the request waited {self.queue_timeout:g} s for {turn.svc.model} (queue-timeout); "
                           "try again shortly")

    def leave(self, turn: Turn) -> None:
        """The request ended, or left while queued."""
        with self.cv:
            if turn.state == GRANTED and turn.holds:
                self.running -= 1
                self.busy[turn.svc] -= 1
                if turn.generation and turn.svc in self.pools:
                    self.in_flight[turn.replica] -= 1
            elif turn.state == WAITING:
                self.queue.remove(turn)
            turn.state = LEFT
            self.cv.notify_all()

    def stop(self) -> None:
        """Shutdown: the waiting requests get an error and no swap starts."""
        with self.cv:
            self.stopping = True
            loaded = list(self.active)
            for turn in self.queue:
                turn.state, turn.error = FAILED, EngineDied("the server is stopping")
            self.queue.clear()
            self.cv.notify_all()
        for svc in self.engines:
            svc.stop()
        with self.cv:
            self.cv.wait_for(lambda: not self._sleep_control)
        for svc in self.engines:
            if svc.external_sleep:
                with svc.fifo:
                    if getattr(svc.engine, "asleep", False) is True:
                        svc.engine.discard()
        if self.cache is not None:                      # the loaded model ends first: a parked one gets its VRAM back to exit
            with self.park_lock:
                parked = self.cache.keys()
            for svc in [r for s in loaded for r in self.replicas_for(s)] + parked:
                close = getattr(svc.engine, "close", None)
                if close is not None:
                    close()
        self.stop_telemetry()

    def sleep_control(self, wake: bool = False) -> str:
        """An external owner takes or returns the GPU between turns, for every loaded model at once; no swap or request
        may overlap."""
        with self.cv:
            if self.stopping or self.swap or self._unloading or self.running or self.queue:
                return Outcome("busy", "another model is swapping, unloading or serving a request")
            generation = self._pause_generation
            if (self.multi or self.pools) and not self.slept and not self.active:
                if wake and self.paused:    # a pause unloaded everything, the next request can load its model
                    self.paused = False
                    self.cv.notify_all()
                    return "awake"
                return "not loaded"
            svcs = list(self.slept or self.active or [self.front])
            self._sleep_control = True
            self._unloading = svcs[-1]
        replicas = [r for svc in svcs for r in self.replicas_for(svc)]
        try:
            result = "not loaded"
            if wake:
                for replica in replicas:
                    result = replica.wake()
                    if result != "awake":
                        break
            else:
                results = []
                try:
                    for replica in replicas:
                        results.append(replica.sleep(external=True))
                        if results[-1] not in ("asleep", "not loaded"):
                            break
                    result = results[-1] if results[-1] not in ("asleep", "not loaded") else (
                        "asleep" if "asleep" in results else "not loaded")
                finally:
                    if len(replicas) > 1 and result != "asleep":
                        for replica in replicas:     # a part held is no hold: the others wake on their next request
                            replica.external_sleep = False
            with self.cv:
                if result == "awake":
                    for svc in svcs:
                        self.active[svc] = None
                # A failed wake leaves admission paused. A newer pause during the device call also wins.
                if wake and self.paused and generation == self._pause_generation and result in ("awake", "not loaded"):
                    self.paused = False
                    return "awake"
            return result
        finally:
            with self.cv:
                self.slept = [svc for svc in svcs if any(r.external_sleep for r in self.replicas_for(svc))]
                self._sleep_control = False
                self._unloading = None
                self.cv.notify_all()

    def pause(self, unload: bool = False) -> str:
        """POST /pause: new requests are refused from now on until POST /wake; `unload` also unloads every loaded
        model through the regular unload path, which defers ("busy") while a request runs or waits."""
        with self.cv:
            self.paused = True
            self._pause_generation += 1
            self.cv.notify_all()
            # Already admitted turns can load a model after the active set is sampled, even when it is empty.
            if unload and (self.queue or self.swap or self._unloading or self._sleep_control or any(self.busy.values())):
                return "busy"
        if not unload:
            return "paused"
        results = []
        for svc in self.loaded_models():
            try:
                results.append(self.unload(svc))
            except (EngineDied, EngineStuck):        # the unload failed: the pause stands, a later one retries it
                results.append("busy")
        if "busy" in results:
            return "busy"
        return "unloaded" if "unloaded" in results else "not loaded"

    def sleep_model(self, svc, wake: bool = False) -> str:
        """One model sleeps as idle-sleep does (its VRAM freed, its next request wakes it) or wakes, every loaded replica
        of a pool, while the others serve. It holds the model like an unload: no swap, unload, load or hold overlaps it."""
        with self.cv:
            if self.stopping or self.slept or self._sleep_control:
                return Outcome("busy", "GPU control is held; POST /wake before using the models")
            if self.swap or self._unloading:
                return Outcome("busy", "another model is swapping or unloading")
            if self.busy[svc] or any(t.svc is svc for t in self.queue):
                return Outcome("busy", "a request is running or queued")
            replicas = [r for r in self.replicas_for(svc) if r.loaded()] if svc in self.active else []
            if not replicas:                            # a parked model wakes through a load, which swaps it in
                return "not loaded"
            self._unloading = svc                       # its new requests wait, and no swap starts
        want = "awake" if wake else "asleep"
        try:
            results = [r.wake() if wake else r.sleep() for r in replicas]
            return next((r for r in results if r != want), want)
        finally:
            with self.cv:
                self._unloading = None
                self.cv.notify_all()

    def unload(self, svc, idle_for: float | None = None) -> str:
        """Unload `svc`: evict a parked model without waking it; else stop its engine and drop it from the loaded."""
        primary = self.primary.get(svc, svc)
        if primary in self.pools:
            return self._unload_pool(primary, svc, idle_for)
        if not self.multi:
            return svc.unload(idle_for=idle_for)
        if not hasattr(svc.engine, "unload"):
            return "unsupported"
        claimed = False
        with self.cv:
            if self.swap is not None and (self.swap["svc"] is svc or svc in self.swap["victims"] and svc in self.active):
                return "busy"
            if self._unloading or any(t.svc is svc for t in self.queue):
                return "busy"
            if svc in self.active:
                if self.busy[svc] > 0:
                    return "busy"
                self._unloading = svc
                claimed = True
        if claimed:
            result = None
            try:
                result = svc.unload(idle_for=idle_for)
                return result
            finally:
                with self.cv:
                    if result in ("unloaded", "not loaded"):
                        self.active.pop(svc, None)
                    self._unloading = None
                    self.cv.notify_all()
        if self.cache is not None:
            with self.park_lock:
                self.prune()
                if svc in self.cache:
                    with self.cv:
                        if (self.swap is not None and self.swap["svc"] is svc) or any(t.svc is svc for t in self.queue):
                            return "busy"
                    if idle_for is not None and time.time() - (svc.last_request_at or svc.started_at) < idle_for:
                        return "busy"
                    self._evict(svc, "unloaded" if idle_for is None else f"idle {idle_for:.0f} s")
                    return "unloaded"
        with self.cv:
            if (self.swap is not None and self.swap["svc"] is svc) or any(t.svc is svc for t in self.queue):
                return "busy"
        return "not loaded"

    def _unload_pool(self, primary, svc, idle_for) -> str:
        replicas = (svc,) if idle_for is not None else self.pools[primary]
        with self.cv:
            if self.swap or self._unloading or (primary in self.active and self.busy[primary]) or any(
                    t.svc is primary for t in self.queue):
                return "busy"
            if idle_for is not None and primary not in self.active:
                return "not loaded"
            self._unloading = primary
        results = []
        try:
            if self.cache is not None and idle_for is None:
                with self.park_lock:
                    self.prune()
                    for replica in replicas:
                        if replica in self.cache:
                            self._evict(replica, "unloaded")
                            results.append("unloaded")
            results.extend(replica.unload(idle_for=idle_for) for replica in replicas)
            if "busy" in results:
                return "busy"
            return "unloaded" if "unloaded" in results else "not loaded"
        finally:
            with self.cv:
                if idle_for is None and all(not r.loaded() for r in replicas):
                    self.active.pop(primary, None)
                self._unloading = None
                self.cv.notify_all()

    def vram(self, reserve_mib):
        """POST /v1/vram: the reserve is the machine's, so every loaded model applies it, and a model loaded later too.
        The answer is the shown model's; with several loaded, `models` has each one's."""
        active = self.shown()
        with self.cv:
            others = [s for s in self.active if s is not active] if len(self.active) > 1 else []
        replicas = [r for s in (active, *others) for r in self.replicas_for(s)]
        for svc in self.engines:
            if svc not in replicas:
                svc.vram_reserve = reserve_mib
        result = self._vram_of(active, reserve_mib)
        if not others:
            return result
        rows = [{"model": active.model, **result}]
        for svc in others:
            try:
                rows.append({"model": svc.model, **self._vram_of(svc, reserve_mib)})
            except (ValueError, EngineDied) as e:      # the shown model's answer stands; this one says why it did not apply
                rows.append({"model": svc.model, "status": "error", "error": str(e)})
        return {**result, "models": rows}

    def _vram_of(self, svc, reserve_mib) -> dict:
        result = svc.vram(reserve_mib)
        if svc in self.pools:
            return {**result, "replicas": [{"gpu": r.gpu_index, **(result if r is svc else r.vram(reserve_mib))}
                                          for r in self.pools[svc]]}
        return result

    def trim(self):
        """POST /v1/trim: every loaded model's engine trims; the reply is the shown model's."""
        active = self.shown()
        for svc in self.engines:
            if svc is not active and svc.loaded():
                try:
                    svc.trim()
                except (ValueError, EngineDied):
                    pass
        return active.trim()

    def trace(self):
        """POST /v1/trace: the shown model's flight recorder dump."""
        return self.shown().trace()

    def clear_cache(self) -> dict:
        """POST /v1/cache/clear: every loaded model's engine empties its conversation cache. The totals are over the
        models that answered; `models` has each one's figures, or the reason it did not answer."""
        active = self.shown()
        with self.cv:
            others = [s for s in self.active if s is not active] if len(self.active) > 1 else []
        rows, totals = [], {"conversations": 0, "ram_mib": 0, "disk_conversations": 0, "disk_mib": 0}
        for svc in (active, *others):
            for r in self.replicas_for(svc):
                try:
                    got = r.clear_cache()
                except (ValueError, EngineDied, TimeoutError) as e:
                    if r is active and not others:
                        raise
                    rows.append({"model": r.model, "status": "error", "error": str(e)})
                    continue
                rows.append({"model": r.model, "status": "ok", **got})
                for k in totals:
                    totals[k] += int(got.get(k) or 0)
        return {"status": "ok", **totals, "models": rows}

    def start_telemetry(self) -> None:
        """One hardware sampler over the cards of every model; the speeds are the shown model's."""
        current = getattr(self.shared, "telemetry", None)
        if current is None or current.stopped():
            from serve.util.telemetry import Telemetry
            cards = list(dict.fromkeys(i for svc in self.engines for i in (getattr(svc, "gpu_indices", None) or [0])))
            sampler = Telemetry(extra=self.telemetry_extra, gpu_indices=cards, tick=lambda: note_peaks(self))
            for svc in [*self.engines, self.shared]:
                svc.telemetry = sampler

    def telemetry_extra(self) -> dict:
        """The speeds the hardware history records: the shown model's, summed with every other loaded model's."""
        shown = self.shown()
        with self.cv:
            others = [s for s in self.active if s is not shown] if len(self.active) > 1 else []
        sample = shown.telemetry_extra()
        if shown in self.pools:
            sample["slot_tok_s"] = [*sample["slot_tok_s"],
                                    *(r["tok_s"] for replica in self.pools[shown][1:] for r in replica.slot_table()[0])]
        for svc in others:
            for replica in self.replicas_for(svc):
                extra = replica.telemetry_extra()
                sample["tok_s"] = (sample.get("tok_s") or 0.0) + (extra.get("tok_s") or 0.0)
                sample["slot_tok_s"] = [*sample["slot_tok_s"], *extra["slot_tok_s"]]
        return sample

    def stop_telemetry(self) -> None:
        sampler = getattr(self.shared, "telemetry", None)
        if sampler is not None:
            sampler.stop()

    def _start_worker(self) -> None:
        if self.worker is None:
            self.worker = threading.Thread(target=self._run, daemon=True, name="router")
            self.worker.start()

    def _grant(self, turn: Turn) -> None:
        replicas = self.pools.get(turn.svc)
        if replicas and turn.generation:
            pool = replicas
            new_session = bool(turn.session and turn.session not in self.pool_sessions[turn.svc])
            if new_session:
                # Rotate a local sequence so unseen sessions alternate across equal replicas.
                cursor = self.pool_session_cursors[turn.svc] % len(pool)
                replicas = pool[cursor:] + pool[:cursor]
            # The least loaded replica by how full it is (requests over its slots), so a card with fewer slots
            # ("max-running": "16,8") gets its share and not half; ties go to the one with more slots. With equal
            # slots this orders exactly as the raw request count did.
            least = min(replicas, key=lambda r: (self.in_flight[r] / self._replica_slots(r), -self._replica_slots(r)))
            preferred = None
            if turn.session:
                sessions = self.pool_sessions[turn.svc]
                preferred = sessions.get(turn.session)
            elif turn.prefix:
                def affinity(replica):
                    length = max((prefix_length(turn.prefix, p) for p in self.pool_prefixes[replica]), default=0)
                    busy = self.in_flight[replica]
                    return (-busy, length) if self.pool_spread else (length, -busy)

                best, candidate = max(((affinity(r), r) for r in replicas), key=lambda item: item[0])
                if self.pool_spread:
                    least = candidate
                elif best[0]:
                    preferred = candidate
            turn.replica = least
            if preferred is not None and self._affinity_takes(preferred, least):
                turn.replica = preferred
            if turn.session:
                if new_session:
                    # Advance past the selected replica in original order for unseen sessions only.
                    self.pool_session_cursors[turn.svc] = (pool.index(turn.replica) + 1) % len(pool)
                sessions[turn.session] = turn.replica
                sessions.move_to_end(turn.session)
                if len(sessions) > POOL_SESSION_LIMIT:
                    sessions.popitem(last=False)
            elif turn.prefix:
                recent = self.pool_prefixes[turn.replica]
                if turn.prefix in recent:
                    recent.remove(turn.prefix)
                recent.append(turn.prefix)
            self.in_flight[turn.replica] += 1
        turn.state = GRANTED
        self.running += bool(turn.holds)
        self.busy[turn.svc] += bool(turn.holds)
        if turn.svc in self.active:
            self.active.move_to_end(turn.svc)          # the most recently used

    def _affinity_takes(self, preferred, least) -> bool:
        """Whether the replica a session or a prompt head prefers takes the turn from the least loaded one. It does
        while it has a free slot; once it is full the turn goes to a sibling with room, and only when every replica
        is full does the queue on the warm cache keep the turn."""
        if self.in_flight[preferred] < self._replica_slots(preferred):
            return True
        return self.in_flight[least] >= self._replica_slots(least)

    def _replica_slots(self, replica) -> int:
        """The slots a replica generates at once, as its engine reports them; one until it says otherwise."""
        batch = getattr(getattr(replica, "engine", None), "batch", 0)
        return batch if isinstance(batch, int) and batch > 0 else 1

    def _grant_batch(self, svc) -> None:
        """Every queued request for `svc` goes now. Caller holds the lock."""
        for turn in [t for t in self.queue if t.svc is svc]:
            self.queue.remove(turn)
            self._grant(turn)
        self.cv.notify_all()

    def _fail_batch(self, svc, error: Exception) -> None:
        for turn in [t for t in self.queue if t.svc is svc]:
            self.queue.remove(turn)
            turn.state, turn.error = FAILED, error
        self.cv.notify_all()

    def _next_swap(self):
        """(the model to load next, the loaded models it ends) once its swap may start, else None; the queued requests
        of loaded models that nothing holds back go first. Caller holds the lock."""
        for svc in dict.fromkeys(t.svc for t in self.queue):
            if not self._held_back(svc):
                self._grant_batch(svc)
        head = next((t.svc for t in self.queue if t.svc not in self.active), None)
        if head is None or self._unloading:
            return None
        victims = self._victims(head)
        return None if any(self.busy[v] for v in victims) else (head, victims)

    def _run(self) -> None:
        while True:
            with self.cv:
                while True:
                    if self.stopping:
                        return
                    step = self._next_swap()
                    if step is not None:
                        break
                    self.cv.wait()
                head, victims = step
                self.swap = {"svc": head, "from": ", ".join(v.model for v in victims) or None, "victims": victims,
                             "phase": "unloading" if victims else "loading", "since": time.time()}
                waiting = len(self.queue)
            failure = self._swap(victims[0] if victims else None, head, waiting, victims[1:])
            with self.cv:
                if failure is None:
                    self.active[head] = None
                    self.swaps += 1
                    self.errors.pop(id(head), None)
                    self._grant_batch(head)
                else:
                    self.errors[id(head)] = str(failure)
                    self._fail_batch(head, load_failure(head.model, failure))
                self.swap = None
                self.cv.notify_all()

    def _swap(self, old, new, waiting: int, more=()) -> Exception | None:
        """End `old` and `more` (park them, with a cache), start `new` (wake it, when parked); the failure, or None."""
        t = time.time()
        victims = [v for v in (old, *more) if v is not None]
        replicas = self.replicas_for(new)
        parked = {}
        if self.cache is not None:
            with self.park_lock:
                self.prune()
                parked = {r: self.cache.take(r) for r in replicas if r in self.cache}
        for replica in replicas:
            replica.load_kind, replica.loading = "wake" if replica in parked else "weights", True
            if hasattr(replica.engine, "load_status"):
                replica.engine.load_status = {}
        loaded = []
        try:
            old = ", ".join(v.model for v in victims)
            print(f"[server] {f'swap {old} ->' if old else 'loading'} {new.model} ({waiting} waiting)", flush=True)
            if victims:
                for replica in (r for v in victims for r in self.replicas_for(v)):
                    if self.cache is not None:
                        if replica.loaded():
                            self._park(replica)
                    else:
                        replica.swap_out()               # at QUIT the engine spills its conversations to disk
                with self.cv:
                    for v in victims:
                        self.active.pop(v, None)
                    self.swap["phase"] = "loading"
            for replica in replicas:
                replica.load()
                loaded.append(replica)
                replica.loading = False
        except Exception as e:  # noqa: BLE001 - fail the waiting batch and leave the other models servable
            if not getattr(e, "shown", False):          # the replica's load printed an engine's start error already
                print(f"[server] error: {new.model} did not load: {e}", flush=True)
            if parked:
                with self.park_lock:
                    for replica, mib in parked.items():
                        if getattr(replica.engine, "asleep", False) is True:
                            self.cache.add(replica, replica.held_mib() or mib)
            for replica in loaded:
                try:
                    replica.swap_out()
                except Exception as cleanup:
                    print(f"[server] warning: ending {new.model} replica failed ({cleanup})", flush=True)
                    with self.cv:
                        self.active[new] = None
            return e
        finally:
            for replica in replicas:
                replica.loading = False
        print(f"[server] swap: {new.model} {'woke' if len(parked) == len(replicas) else 'ready'} in {time.time() - t:.1f} s", flush=True)
        return None

    def _park(self, svc) -> None:
        """Leave `svc` asleep in RAM if its state fits the cache and the RAM; else end it, saying why."""
        why = []

        def fits():
            reason = svc.park_refusal(self.ram_floor_mib)
            if reason is None:
                need = svc.park_need_mib()
                if need is None:
                    reason = "its RAM use cannot be read"
                elif need > self.cache.budget_mib:
                    reason = f"it holds {gib(need)}, over the {gib(self.cache.budget_mib)} budget"
            if reason:
                why.append(reason)
            return reason

        deadline = time.time() + PARK_BUSY_WAIT_S
        while True:
            out = svc.park(fits)
            if out != "busy" or time.time() >= deadline:
                break
            time.sleep(0.1)
        with self.park_lock:
            held = svc.held_mib() if out == "asleep" else None
            if held is not None:
                over = self.cache.eviction_for(held)
                if over is None:
                    why.append(f"it holds {gib(held)}, over the {gib(self.cache.budget_mib)} budget")
                    held = None
                else:
                    for other in over:
                        self._evict(other, f"the budget needs {gib(held)} for {svc.model}")
            if held is None:
                print(f"[server] not parked: {svc.model}: {why[0] if why else out}, ended", flush=True)
                svc.swap_out()
                return
            self.cache.add(svc, held)
            print(f"[server] parked {svc.model}: {gib(held)} in RAM, {gib(self.cache.total_mib())} of "
                  f"{gib(self.cache.budget_mib)} parked", flush=True)
            for other in self.cache.over_budget():
                self._evict(other, "over the budget")

    def _evict(self, svc, why: str) -> None:
        """End a parked model: the books first, then its engine. Caller holds `park_lock`."""
        held = self.cache.take(svc)
        try:
            svc.evict()
        except Exception as e:  # noqa: BLE001 - one engine that will not end must not stop the others from being ended
            print(f"[server] warning: ending parked {svc.model} failed ({e})", flush=True)
        print(f"[server] unparked {svc.model}: {why}, {gib(held)} freed, {gib(self.cache.total_mib())} of "
              f"{gib(self.cache.budget_mib)} parked", flush=True)

    def prune(self) -> None:
        """Forget parked models whose engine ended by itself."""
        with self.park_lock:
            for svc in self.cache.keys():
                if not svc.engine.alive():
                    held = self.cache.take(svc)
                    print(f"[server] unparked {svc.model}: its engine ended, {gib(held)} freed", flush=True)

    def guard_once(self) -> None:
        """One look at the RAM: the least recently used parked model is ended when what is available is under the floor."""
        with self.park_lock:
            self.prune()
            avail = available_ram_mib()
            key = self.cache.short_of_ram(avail, self.ram_floor_mib)
            if key is not None:
                self._evict(key, f"RAM: {avail} MiB available, under the {self.ram_floor_mib} MiB floor")

    def start_guard(self) -> None:
        """Keep the machine's RAM above the floor while models are parked."""
        def loop():
            while not self.stopping:
                time.sleep(GUARD_BEAT_S)
                self.guard_once()
        threading.Thread(target=loop, daemon=True, name="park-guard").start()
