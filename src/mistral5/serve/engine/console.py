"""The engine's console lines, sent once the server asks with STATS (src/program/serve/console_stats.hpp), and what
/slots and /metrics show of them.

    XSLOT <slot> <windows> <tokens> <hits> <lookups> <offloaded> <files> <accepted>/<offered>,...
        the counts of the slot's current or last request run, from its start
    XMAP <kind> <total> <homes> <routed>,...
        the map's cells (576, or one per pair when fewer): one home digit per cell (0 VRAM, 1 peer card, 2 RAM,
        3 file) and its lookups since the last XMAP line.  kind "experts": a cell is a slice of the model's
        (layer, expert) pairs, its home the slowest tier serving over a quarter of its lookups; kind "weights" (a
        dense model): a slice of the layers' weight bytes, its home where most of them live, all counts 0
    XGAP v=1 enabled=... bar_ms=... now_ms=... start_ms=... counts=... gap_max_ms=... decode_busy_s=...
        decode_tokens=... last=... slots=...
        the decode-gap warnings (src/program/serve/decode_gaps.hpp): the over-bar gap counts by cause, the latest
        gaps and the last gap of every slot, at most once a second.
        decode_busy_s and decode_tokens cover the decode windows only (not prompt reads, not a solo request's
        first window): both count the very same windows.
"""
from __future__ import annotations

import collections
import re
import threading
import time

LINES = ("XSLOT ", "XMAP ", "XGAP ")
HISTORY = 60            # seconds of tokens per window kept per slot
RATE_SPAN_S = 2.0       # the lookup rates are over the lines of the last seconds
STALE_S = 2.5           # no line for this long: no window runs (a prompt read, or idle), the rates are 0
RATE_MAP_S = 1.0        # the expert map's lookups a second are over about this many seconds of XMAP lines
DECAY = 0.85            # a sampled expert's recent lookups fade by this much a second

COUNTS = ("windows", "tokens", "hits", "lookups", "offloaded", "files")

GAP_COUNTS = ("window_gpu", "cpu_offload", "kv", "emit", "idle", "command", "other")


def parse_xslot(line: str) -> tuple[int, dict] | None:
    """An XSLOT line as (slot, counts); None when it is not one."""
    f = line.split()
    if len(f) < 9 or f[0] != "XSLOT":
        return None
    try:
        counts = dict(zip(COUNTS, (int(x) for x in f[2:8])))
        accept = [] if f[8] == "-" else [tuple(int(v) for v in p.split("/")) for p in f[8].split(",")]
        return int(f[1]), {**counts, "accept": accept}
    except ValueError:
        return None


MAP_KINDS = ("experts", "weights")


def parse_xmap(line: str) -> tuple[str, int, list[int], list[int]] | None:
    """An XMAP line as (kind, total, homes, routed); None when it is not one.  The kind is "experts" (total pairs,
    routed their lookups) or "weights" (a dense model: total bytes of its layers, routed all 0)."""
    f = line.split()
    if len(f) < 5 or f[0] != "XMAP" or f[1] not in MAP_KINDS:
        return None
    try:
        homes = [int(c) for c in f[3]]
        routed = [int(x) for x in f[4].split(",")]
        total = int(f[2])
    except ValueError:
        return None
    return (f[1], total, homes, routed) if len(homes) == len(routed) else None


def parse_xgap(line: str) -> dict | None:
    """An XGAP line as its fields, the times still the engine's steady ms; None when it is not one, a field does
    not parse or a known counts name is repeated or missing.  An unknown key or an unknown counts name is ignored:
    a newer engine's addition.  A last= site is kept whole even when it holds a ':'."""
    f = line.split()
    if not f or f[0] != "XGAP":
        return None
    w = {}
    for word in f[1:]:
        key, sep, value = word.partition("=")
        if not sep:
            return None
        w[key] = value
    try:
        if int(w["v"]) != 1:                      # not this format: a later version is parsed differently
            return None
        cp = {}
        for p in w["counts"].split(","):
            name, sep, value = p.partition(":")
            if not sep:
                return None
            if name not in GAP_COUNTS:            # an unknown cause: a newer engine's addition, ignored
                continue
            if name in cp:                        # a known cause repeated: reject the line
                return None
            cp[name] = int(value)
        if len(cp) != len(GAP_COUNTS):            # a known cause missing: reject the line
            return None
        last = [] if w["last"] == "-" else [
            {"slot": int(p[0]), "t_ms": int(p[1]), "gap_ms": float(p[2]), "cause": p[3], "site": p[4]}
            for p in (e.split(":", 4) for e in w["last"].split(";"))]
        slots = {} if w["slots"] == "-" else {p[0]: float(p[1]) for p in (e.split(":") for e in w["slots"].split(","))}
        return {"v": int(w["v"]), "enabled": w["enabled"] == "1", "bar_ms": float(w["bar_ms"]),
                "now_ms": int(w["now_ms"]), "start_ms": int(w["start_ms"]),
                "counts": cp, "gap_max_ms": float(w["gap_max_ms"]),
                "decode_busy_s": float(w["decode_busy_s"]), "decode_tokens": int(w["decode_tokens"]),
                "last": last, "slots": slots}
    except (IndexError, KeyError, ValueError):
        return None


class ConsoleLines:
    """The latest XSLOT counts of each slot, the recent deltas behind their rates, the expert map and the latest
    XGAP."""

    def __init__(self, clock=time.time):
        self.clock = clock
        self.lock = threading.Lock()
        self.slots: dict[int, dict] = {}
        self.runs: dict[int, collections.deque] = {}        # slot -> (start time, its latest counts) per engine run
        self.deltas: dict[int, collections.deque] = {}      # slot -> (time, d counts)
        self.per_s: dict[int, collections.deque] = {}       # slot -> (second, d tokens, d windows)
        self.map: dict | None = None
        self.gap: tuple[dict, float] | None = None       # the latest XGAP and the time it was received
        self._expert_totals = {"vram": 0, "peer": 0, "ram": 0, "ssd": 0}
        self._has_expert_lookups = False
        self._accept_pos: list[list[int]] = []           # [accepted, offered] per 0-based draft position

    def feed(self, line: str) -> bool:
        """Take an XSLOT, XMAP or XGAP line; False for any other line."""
        if not line.startswith(LINES):
            return False
        now = self.clock()
        if line.startswith("XSLOT "):
            got = parse_xslot(line)
            if got is not None:
                self._slot(got[0], got[1], now)
        elif line.startswith("XMAP "):
            got = parse_xmap(line)
            if got is not None:
                self._map(*got, now)
        else:
            got = parse_xgap(line)
            if got is not None:
                with self.lock:
                    self.gap = (got, now)
        return True

    def _slot(self, b: int, c: dict, now: float) -> None:
        with self.lock:
            prev = self.slots.get(b)
            # an engine run starts from zero: its first line counts from there
            runs = self.runs.setdefault(b, collections.deque(maxlen=16))
            new_run = prev is None or c["windows"] < prev["windows"] or any(c[k] < prev[k] for k in COUNTS)
            prev_acc = [] if new_run else (prev.get("accept") or [])
            if new_run:
                prev = dict.fromkeys(COUNTS, 0)
                runs.append((now, c))
            else:
                runs[-1] = (runs[-1][0], c)
            d = {k: max(0, c[k] - prev[k]) for k in COUNTS}
            if d["lookups"] + d["offloaded"] > 0:
                self._has_expert_lookups = True
                miss = max(0, d["lookups"] - d["hits"])
                ssd = min(d["files"], miss)
                self._expert_totals["vram"] += d["hits"]
                self._expert_totals["peer"] += d["offloaded"]
                self._expert_totals["ssd"] += ssd
                self._expert_totals["ram"] += max(0, miss - ssd)
            acc = c.get("accept") or ()
            if len(acc) > len(self._accept_pos):
                self._accept_pos.extend([0, 0] for _ in range(len(acc) - len(self._accept_pos)))
            for j, (a, o) in enumerate(acc):
                pa, po = prev_acc[j] if j < len(prev_acc) else (0, 0)
                self._accept_pos[j][0] += max(0, a - pa)
                self._accept_pos[j][1] += max(0, o - po)
            self.slots[b] = c
            self.deltas.setdefault(b, collections.deque(maxlen=16)).append((now, d))
            if d["windows"] > 0:
                q = self.per_s.setdefault(b, collections.deque(maxlen=HISTORY * 3))
                sec = int(now)
                if q and q[-1][0] == sec:
                    q[-1] = (sec, q[-1][1] + d["tokens"], q[-1][2] + d["windows"])
                else:
                    q.append((sec, d["tokens"], d["windows"]))

    def _map(self, kind: str, total: int, homes: list[int], routed: list[int], now: float) -> None:
        with self.lock:
            m = self.map
            if m is None or len(m["recent"]) != len(routed):
                dt, recent = 1.0, [0.0] * len(routed)
            else:
                dt = min(5.0, max(0.05, now - m["t"]))
                k = DECAY ** dt
                recent = [r * k for r in m["recent"]]
            lines = m["lines"] if m is not None and len(m["recent"]) == len(routed) else collections.deque(maxlen=16)
            lines.append((now, dt, routed))
            self.map = {"t": now, "kind": kind, "total": total, "homes": homes, "lines": lines,
                        "recent": [r + n for r, n in zip(recent, routed)]}

    def slot(self, b: int, since: float | None = None) -> dict:
        """Slot `b`'s console fields: acceptance by draft position and its own expert split over the request that
        started at `since` (a request may take several engine runs: theirs added up; None: the last run), tokens per
        window a second and the lookup rates; each None when the engine sent nothing for it."""
        now = self.clock()
        with self.lock:
            runs = list(self.runs.get(b) or [])
            deltas = list(self.deltas.get(b) or [])
            per_s = list(self.per_s.get(b) or [])
        # a request with no run of its own yet (still waiting or reading) has no figures: not the slot's last request's
        mine = [r for t, r in runs if t >= since] if since is not None else [r for _, r in runs[-1:]]
        if not mine:
            return {"accept_pos": None, "accept_hist": None, "hit": None}
        c = {k: sum(r[k] for r in mine) for k in COUNTS}
        n = max(len(r["accept"]) for r in mine)
        c["accept"] = [tuple(sum(r["accept"][j][i] for r in mine if j < len(r["accept"])) for i in (0, 1)) for j in range(n)]
        accept = [round(a / o, 3) for a, o in c["accept"] if o > 0] or None
        by_sec = {s: t / w for s, t, w in per_s if w > 0}
        last = int(now)
        hist = [round(by_sec[s], 2) if s in by_sec else None for s in range(last - HISTORY + 1, last + 1)]
        out = {"accept_pos": accept, "accept_hist": hist if any(v is not None for v in hist) else None,
               "hit": self._hit(c, deltas, now)}
        if c["accept"]:     # the drafts a window offers count at each position they reach: their sum is all of them
            out["drafts_accepted"] = sum(a for a, _ in c["accept"])
            out["drafts_offered"] = sum(o for _, o in c["accept"])
        return out

    @staticmethod
    def _hit(c: dict, deltas: list, now: float) -> dict | None:
        routed = c["lookups"] + c["offloaded"]
        if routed <= 0:
            return None                         # a dense model, or no window yet
        cpu = c["lookups"] - c["hits"]
        out = {"vram": round(c["hits"] / routed, 3), "peer": round(c["offloaded"] / routed, 3),
               "cpu": round(cpu / routed, 3), "lookups_s": None, "peer_s": None, "ram_s": None}
        recent = [(t, d) for t, d in deltas if now - t <= RATE_SPAN_S]
        if deltas and now - deltas[-1][0] > STALE_S:
            out.update(lookups_s=0, peer_s=0, ram_s=0)          # the slot's windows stopped
        elif len(recent) >= 2:
            span = recent[-1][0] - recent[0][0]
            if span > 0:
                d = {k: sum(x[1][k] for x in recent[1:]) for k in ("hits", "lookups", "offloaded")}
                out.update(lookups_s=round((d["lookups"] + d["offloaded"]) / span),
                           peer_s=round(d["offloaded"] / span), ram_s=round((d["lookups"] - d["hits"]) / span))
        return out

    def expert_map(self) -> dict | None:
        """The map's sample: each expert's home, its lookups a second lately and a count of its recent lookups that
        fades by DECAY a second; None before the first XMAP line."""
        now = self.clock()
        with self.lock:
            m = self.map
            if m is None:
                return None
            t_map, kind, total, homes, recent = m["t"], m["kind"], m["total"], list(m["homes"]), list(m["recent"])
            lines = list(m["lines"])
        age = max(0.0, now - t_map)
        k = DECAY ** age
        # lookups a second over the lines of about the last second: a line sent early (a request's start or end) covers
        # only a moment, and alone would read as no lookups for most experts
        span, sums = 0.0, [0] * len(recent)
        if age <= STALE_S:
            for _, dt, routed in reversed(lines):
                if span >= RATE_MAP_S:
                    break
                span += dt
                sums = [a + n for a, n in zip(sums, routed)]
        return {"kind": kind, "total": total, "window_s": 1, "tier": homes,
                "routed": [round(n / span, 2) if span > 0 else 0 for n in sums],
                "recent": [round(r * k, 2) for r in recent]}

    def prom_totals(self) -> dict:
        """Cumulative expert lookup tiers and per-position draft acceptance since the engine started."""
        with self.lock:
            return {
                "expert_lookups": dict(self._expert_totals) if self._has_expert_lookups else None,
                "accept_pos": [(a, o) for a, o in self._accept_pos] if self._accept_pos else None,
            }

    def gaps(self) -> dict | None:
        """The decode-gap warnings of the latest XGAP, its steady-clock times placed on the server's clock with the
        receive time r as `epoch(t_ms) = r - (now_ms - t_ms) / 1000`; card is None: this engine does not say which
        card a slot runs on. None before the first XGAP line."""
        with self.lock:
            if self.gap is None:
                return None
            h, r = self.gap

        def epoch(t_ms: int) -> float:
            return r - (h["now_ms"] - t_ms) / 1000

        return {"v": h["v"], "enabled": h["enabled"], "bar_ms": h["bar_ms"], "counts": dict(h["counts"]),
                "gap_max_ms": h["gap_max_ms"],
                "last": [{"slot": g["slot"], "card": None, "t": round(epoch(g["t_ms"]), 3), "gap_ms": g["gap_ms"],
                          "cause": g["cause"], "site": g["site"]} for g in h["last"]],
                "slots": dict(h["slots"]), "decode_busy_s": h["decode_busy_s"], "decode_tokens": h["decode_tokens"],
                "engine_start": epoch(h["start_ms"])}


def norm_bus(bus) -> str:
    """A PCI address as domain:bus:device.function in plain hex, so NVML's and CUDA's spellings compare equal."""
    m = re.fullmatch(r"([0-9a-fA-F]+):([0-9a-fA-F]+):([0-9a-fA-F]+)\.([0-7])", str(bus or "").strip())
    return ":".join(f"{int(x, 16):x}" for x in m.groups()[:3]) + "." + m.group(4) if m else ""


def parse_cards(words) -> dict[str, dict]:
    """INFO cards=<bus>/<expert slots>/<GB/s or ->/<expert MiB>/<KV MiB or ->;... as
    {bus: {expert_slots, h2d_gbps, experts, kv}} (experts and kv in bytes; kv None when the engine does not say)."""
    out = {}
    for part in str(words or "").split(";"):
        f = part.split("/")
        if len(f) != 5:
            continue
        try:
            out[norm_bus(f[0])] = {"expert_slots": int(f[1]), "h2d_gbps": None if f[2] == "-" else float(f[2]),
                                   "experts": int(f[3]) << 20, "kv": None if f[4] == "-" else int(f[4]) << 20}
        except ValueError:
            continue
    return out


def parse_peer_slots(words) -> dict[str, dict]:
    """The peer tiers' slot state and cumulative promotion-refill skips at the request boundary."""
    counts = ("allocated", "mapped", "in_flight", "loaned")
    reasons = ("no_source_mapping", "source_in_flight", "destination_mapped", "missing_host_copy", "destination_in_flight")
    out = {}
    for part in str(words or "").split(";"):
        bus, *fields = part.split("/")
        if (not bus or len(fields) != len(counts) + len(reasons) + 1 or not all(v.isdecimal() for v in fields[:-1])
                or not fields[-1].removeprefix("-").isdecimal()):
            continue
        values = list(map(int, fields))
        out[norm_bus(bus)] = {**dict(zip(counts, values)), "unaccounted": values[-1],
                              "skipped_refills": dict(zip(reasons, values[len(counts):-1]))}
    return out


def parse_l3(words) -> list[list[int]]:
    """INFO cpu_l3=0-7,16-23;8-15,24-31 as the logical processors of each L3 cache."""
    groups = []
    for part in str(words or "").split(";"):
        g = []
        for r in part.split(","):
            lo, _, hi = r.partition("-")
            if lo.isdigit() and (not hi or hi.isdigit()):
                g.extend(range(int(lo), int(hi or lo) + 1))
        if g:
            groups.append(g)
    return groups


def engine_facts(info: dict) -> tuple[dict, list[list[int]]]:
    """Takes the per-card and CPU words out of the engine's INFO facts; with cards, the engine's expert slots are
    their sum, the one count every view shows."""
    cards = parse_cards(info.pop("cards", None))
    for bus, slots in parse_peer_slots(info.pop("peer_slots", None)).items():
        if bus in cards:
            cards[bus]["peer_slots"] = slots
    l3 = parse_l3(info.pop("cpu_l3", None))
    if cards:
        info["expert_slots"] = sum(c["expert_slots"] for c in cards.values())
    return cards, l3


def hardware_view(now: dict, static: dict, info: dict, cards: dict, l3: list[list[int]]) -> dict:
    """The sampler's reading with what needs the engine: each card's experts, measured link and VRAM split (the expert
    slots, the KV cache when the engine says, and the rest of what is in use: weights, workspaces, other processes), the
    load of each L3 group of processors (a CCD), and used RAM split into the engine's expert tier and the rest."""
    hw = dict(now)
    bus = {g.get("index"): norm_bus(g.get("bus")) for g in static.get("gpus") or []}
    gpus = []
    for g in hw.get("gpus") or []:
        c = cards.get(bus.get(g.get("index")), {})
        used, parts = g.get("mem_used"), None
        if c and isinstance(used, int):
            kv = c["kv"] or 0
            parts = {"experts": c["experts"], "kv": c["kv"], "other": max(0, used - c["experts"] - kv)}
        gpu = {**g, "expert_slots": c.get("expert_slots"), "h2d_gbps": c.get("h2d_gbps"), "vram_parts": parts}
        if "peer_slots" in c:
            gpu["peer_slots"] = c["peer_slots"]
        gpus.append(gpu)
    hw["gpus"] = gpus
    cores = hw.pop("cpu_cores", None)
    hw["cpu_ccd"] = None
    if cores and len(l3) > 1:
        loads = [[cores[i] for i in g if i < len(cores)] for g in l3]
        hw["cpu_ccd"] = [round(sum(v) / len(v), 1) if v else None for v in loads]
    cached, used = hw.pop("ram_cached", None), hw.get("ram_used")
    hw["ram_parts"] = None
    if isinstance(cached, int) and isinstance(used, int):
        experts = min(used, int(info.get("ram_experts_mib") or 0) << 20)
        hw["ram_parts"] = {"experts": experts, "page_cache": cached, "other": used - experts}
    return hw
