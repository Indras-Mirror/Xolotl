"""The service's constants and small helpers, and its state: construction, the model's properties, totals and budgets."""
from __future__ import annotations

import collections
import threading
import time

from serve.engine.mock import Engine
from serve.frontend import LITERAL_TAGS, ChatTemplate
from serve.prompt import CTX_SLACK
from serve.util.logbuf import LogBuffer
from serve.security import LOOPBACK_NAMES
from serve.util.lazy import Lazy
from serve.models import Dialect, dialect_for
from serve.util.text import Detokenizer, control_literals
from serve.engine.image_source import ImageSources
from serve.engine.vision import VIDEO_MAX_TOKENS, Vision
from serve.config import GRAMMAR_DEFAULT
from serve.monitor import Monitor


# trailing effort turn (effort_end): sentences for the non-default efforts
EFFORT_TEXT = {"low": "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the "
                      "conclusion without unnecessary elaboration.",
               "medium": "Reasoning effort is set to medium. Think as much as the task needs, without unnecessary "
                         "elaboration."}
# the Qwen dialect's closer of thinking; other dialects carry their own
REASONING_CLOSE = "\n</think>\n\n"
REASONING_WRAP_UP = "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n"
# Automatic answer room: thinking leaves the answer max(512, cap // 4) tokens, at most half the cap; a cap below
# ANSWER_ROOM_MIN_CAP is too small to split and is left as it is.
GREEDY_DROPS = ("presence_penalty", "frequency_penalty", "repetition_penalty", "penalty_last_n")  # defaults a greedy request skips
ANSWER_ROOM_MIN_CAP = 32
ANSWER_RESERVE_MIN = 512
WRAP_SOFT_MAX = 32          # tokens a budget wrap that stops the engine softly may keep past the budget
QUOTE_CONTINUE_MAX = 8      # markers the answer may end on inside a quote that the reply goes on past
QUEUE_BEAT_S = 10.0         # a request waiting for the single turn sends a keep-alive this often
KEEPALIVE_S = 10.0          # a stream quiet this long (a held-back tool argument) gets a keep-alive
# the engine ended a running request with finish `room`: the KV pool could not back its next tokens
KV_GROW_ERR = ("the KV pool had no room for this conversation to grow while every running request waited for room; "
               "the conversation is kept, so asking again continues it")
# live tok/s is a windowed rate: a mean since the first token spikes at the start of an answer
RATE_WINDOW_S = 2.0
RATE_SAMPLES = 1024         # (time, generated) samples kept per request: the window at up to ~500 tok/s, one per token
LOG_FIRST_LINES = 300        # lines /api/logs returns to a client with none
LOG_MAX_LINES = 500          # ... and its maximum per answer
REQUESTS_SHOWN = 12        # finished requests /metrics lists
# the fastest whole request counts only when big enough that fixed costs do not decide it
BEST_MIN_OUT = 256          # output tokens, for the best decode rate
BEST_MIN_READ = 4096        # newly read prompt tokens, for the best prefill rate
BEST_MAX_READ_TOK_S = 200000  # a prompt read faster than this pairs the wrong token count with the wrong time
RATE_MIN_SPAN_S = 0.25      # below this span there is no rate yet: use the mean with the span floored


class Outcome(str):
    """A refusal's status (still a plain str to compare: "busy", "no ram", ...) with its reason and numbers, which the
    HTTP body carries: `reason` text and `fields` (e.g. ram_free_mib, state_mib, keep_mib)."""

    def __new__(cls, status: str, reason: str | None = None, **fields):
        out = super().__new__(cls, status)
        out.reason, out.fields = reason, fields
        return out


class RamShort(ValueError):
    """The RAM check's refusal to hold a sleeping engine's GPU state: the message and the numbers in `fields`."""

    def __init__(self, free_mib: int, state_mib: int, keep_mib: int, floor: bool = False):
        self.fields = {"ram_free_mib": free_mib, "state_mib": state_mib, "keep_mib": keep_mib}
        super().__init__(f"RAM: {free_mib} MiB free, {state_mib} MiB of GPU state to hold and "
                         f"{'the ' if floor else ''}{keep_mib} MiB {'floor ' if floor else ''}to keep")


def prompt_tokens_seen(prompt_tokens: int, last: dict) -> int:
    """Prompt tokens a request got through: all, unless the DONE line shows a cancel mid-read (reused + read)."""
    read = last.get("prompt_read")
    if read is None or last.get("finish") != "cancel":
        return prompt_tokens
    return min(prompt_tokens, int(last.get("reused") or 0) + int(read))


def pass_effective(engine, pass_last0, cap: int, max_new: int, n: int, seg_len: int,
                   *, rest_of_ctx: bool = False, drained: bool = False, live: bool = False) -> tuple[int, int, bool]:
    """Effective pass cap, remaining physical room, and whether the pass reached its cap."""
    run_last = getattr(engine, "last", None)
    fresh_last = run_last if isinstance(run_last, dict) and run_last is not pass_last0 else None
    pp = engine.prompt_progress() if hasattr(engine, "prompt_progress") else {}
    last_cap = fresh_last.get("effective_cap") if fresh_last is not None else None
    last_prompt = fresh_last.get("effective_prompt") if fresh_last is not None else None
    eff_cap = (pp.get("cap") or last_cap) if live else (last_cap or pp.get("cap"))
    eff_prompt = (pp.get("prompt") or last_prompt) if live else (last_prompt or pp.get("prompt"))
    pass_cap = min(cap, int(eff_cap)) if eff_cap and int(eff_cap) > 0 else cap
    ctx_now = getattr(engine, "max_context", 0) or getattr(engine, "known_ctx", 0)
    room_left = max_new - n
    if pass_cap < cap:
        room_left = min(room_left, pass_cap - seg_len)
    if rest_of_ctx and eff_prompt and ctx_now > 0:
        room_left = min(room_left, ctx_now - CTX_SLACK - int(eff_prompt) - seg_len)
    room_left = max(0, room_left)
    hit_cap = (
        room_left == 0
        or (drained and fresh_last is not None and fresh_last.get("finish") == "length")
    )
    return pass_cap, room_left, hit_cap


READ_PRINT_EVERY = 5.0      # seconds between the prompt-reading lines
LIVE_EVERY_S = 2.0          # seconds between the live lines
LIVE_MIN_S = 0.5            # seconds of generation before the live line shows a slot's rate
MIN_RATE_TOKENS = 16        # a reply of fewer tokens shows no wall-clock rate
MIN_PP_RATE_TOKENS = 512    # a prompt read of fewer newly read tokens shows its time, not a rate


def slot_tag(slot: int | None) -> str:
    """A slot as the console names it: s1, s2, ..."""
    return "s?" if slot is None else f"s{slot + 1}"


def spill_of(info: dict) -> dict | None:
    """The experts only the file holds, from the engine's INFO words: {experts, total, bytes}, None when none are."""
    words = {k: info.pop(f"spill_{k}", None) for k in ("experts", "total", "bytes")}
    return words if isinstance(words["experts"], int) and words["experts"] > 0 else None


def wait_shares(waits: list[float] | None, decode_ms: float | None) -> str | None:
    """`time=` of the closing line: the shares of the reply's time the engine waited for the main card (with the copies
    to it), then for the CPU, the second card and the drive, whichever is still not done after the ones before it."""
    if not waits or not decode_ms or sum(waits) <= 0:
        return None
    parts = [(n, ms / decode_ms * 100) for n, ms in zip(("gpu", "cpu", "gpu2", "drive"), waits)]
    parts.append(("other", max(0.0, 100 - sum(p for _, p in parts))))
    return "time=" + ",".join(f"{n} {p:.0f}%" for n, p in parts if p >= 0.5)


def done_line(slot: int | None, prompt_total: int, generated: int, finish: str, cancelled: bool,
              timings: dict | None, ttft: float | None, wall_rate: float, dl: float | None = None,
              hit: float | None = None, pcie: float | None = None, ssd: float | None = None,
              waits: str | None = None) -> str:
    """The request's closing log line: slot, prompt (total, cached, read time, read rate), reply (count, rate,
    drafts accepted, tokens per window), time to the first token, end, expert cache hit and PCIe share.
    `timings` is request_timings(); None when the engine gave no clock."""
    t = timings or {}
    pp = f"pp={prompt_total}/{t.get('cache_n') or 0}c"
    if t.get("prompt_ms") is not None:
        pp += f" {t['prompt_ms'] / 1000:.1f}s"
        if (t.get("prompt_n") or 0) >= MIN_PP_RATE_TOKENS and t.get("prompt_per_second"):
            pp += f" {t['prompt_per_second']:.0f}t/s"
    rate = t.get("predicted_per_second") or (wall_rate if generated >= MIN_RATE_TOKENS else 0.0)
    tg = f"tg={generated}" + (f" {rate:.1f}t/s" if generated and rate else "")
    if t.get("draft_n"):
        tg += f" acc={t['draft_n_accepted'] / t['draft_n'] * 100:.0f}%"
        if dl is not None:
            tg += f" dl={dl:.1f}"
    groups = [pp, tg]
    if ttft is not None:
        groups.append(f"ttft={ttft:.1f}s")
    groups.append("end=" + ("cancelled" if cancelled or finish == "cancel" else finish))
    if hit is not None:
        groups.append(f"hit={hit * 100:.1f}%")
    if pcie is not None:
        groups.append(f"pcie={pcie * 100:.1f}%")
    if ssd is not None:
        groups.append(f"ssd={ssd * 100:.1f}%")
    if waits:
        groups.append(waits)
    return f"[server] {slot_tag(slot)} done  " + "  ".join(groups)


def request_timings(prompt_tokens: int, generated: int, last: dict, *, windows: int = 0, window_tokens: int = 0) -> dict | None:
    """A request's `timings` in llama.cpp's names from the engine's DONE figures; None without an engine clock."""
    if last.get("prompt_ms") is None:
        return None
    cache_n = int(last.get("reused") or 0)
    prompt_n, prompt_ms, decode_ms = max(0, prompt_tokens - cache_n), float(last["prompt_ms"]), float(last.get("decode_ms") or 0)
    decoded = int(last.get("generated") or generated)          # the engine's count gives the rate
    read_ms = float(last["read_ms"]) if last.get("read_ms") is not None else None   # the engine's net read, or none
    # the rate's numerator: the tokens read by exactly the runs whose times sum into read_ms — the merged request
    # figure (`read_n`), or, in a line no merge touched, the last run's own `prompt_read`, which pairs with its
    # own `read_ms`.  Zero tokens or zero ms report their figures but never a rate; nothing reported, no figures.
    read_n = int(last["read_n"]) if last.get("read_n") is not None else int(last.get("prompt_read") or 0)
    return {"cache_n": cache_n, "prompt_n": prompt_n, "prompt_ms": round(prompt_ms, 1),
            "prompt_per_token_ms": round(prompt_ms / prompt_n, 3) if prompt_n else None,
            "prompt_per_second": round(prompt_n / (prompt_ms / 1000), 1) if prompt_n and prompt_ms > 0 else None,
            "predicted_n": generated, "predicted_ms": round(decode_ms, 1),
            "predicted_per_token_ms": round(decode_ms / decoded, 3) if decoded else None,
            "predicted_per_second": round(decoded / (decode_ms / 1000), 1) if decoded and decode_ms > 0 else None,
            # the net read only when the engine reported it, over the tokens those same runs read (never the reused ones)
            **({"read_ms": round(read_ms, 1),
                "read_per_second": round(read_n / (read_ms / 1000), 1) if read_n and read_ms > 0 else None}
               if read_ms is not None else {}),
            **({"decode_windows": windows, "decode_window_tokens": window_tokens} if windows else {}),
            # draft counts only when reported
            **({"draft_n": int(last["drafts_offered"]), "draft_n_accepted": int(last["drafts_accepted"])}
               if last.get("drafts_offered") is not None else {})}


def _refuse_images(why: str):
    """A request refused for its images: the client gets the 400, the log says why."""
    print(f"[server] error: {why}", flush=True)
    raise ValueError(why)


class ServiceCore:
    """Service's state: what it is built with, the loaded model's properties, the saved totals, the budgets."""
    loading = booting = False                      # a load or wake runs; the start-up load runs
    load_kind = "weights"                               # what the running load is: "weights" or "wake"
    on_loaded = None                                    # called after each weights load or wake this service ran
    external_sleep = False                              # only an explicit wake may take the GPU back
    kv_formats = None                                   # the engine's --kv list for this model: supported, default, experimental
    card = None                                         # the console's model-menu facts: cards, KV type, slots
    vision_card = None                                  # the card of a numbered vision sidecar, beside the engine's
    _effort_probe = None                                # (template, dialect, effort) -> effort_tiers()'s answer
    boot_error = None                                   # the start-up load's failure, for the requests queued behind it
    start_tries = None                                  # tries of a load other than the start-up's (None: the engine's)

    def model_entry(self) -> dict:
        """This model's row in /v1/models: the OpenAI model object, plus what clients read from it — the context as
        `context_length` beside `meta.n_ctx`, the effort tiers the dialect takes as `reasoning`, and the engine's `kv` formats."""
        value = "loading" if self.loading else "loaded" if self.loaded() else "unloaded"
        n_ctx = (self.engine.max_context or getattr(self.engine, "known_ctx", 0)
                 or getattr(self.engine, "configured_ctx", 0))
        row = {"id": self.model, "object": "model", "created": int(self.started_at), "owned_by": "xolotl",
               "source": "preset",
               "status": {"value": value},
               "asleep": getattr(self.engine, "asleep", False) is True,
               "meta": {"n_ctx": n_ctx},
               "architecture": {"input_modalities": ["text", "image"] + (["video"] if self.video_on() else [])
                                if self.vision is not None else ["text"],
                                "output_modalities": ["text"]},
               "reasoning": self.reasoning_entry()}
        if self.kv_formats:
            row["kv"] = dict(self.kv_formats)
        if self.card:
            row["xolotl"] = dict(self.card)
        if n_ctx:
            row["context_length"] = n_ctx       # the top-level field OpenAI-shaped clients read; an unknown context is left out
        return row

    def _think_close_tag(self) -> str:
        return (self.dialect.reasoning_close or "").strip() or "</think>"

    def think_close_id(self) -> int:
        """The token id that closes a thinking block (`dialect.reasoning_close`, default `</think>`)."""
        tag = self._think_close_tag()
        ids = self.tok.encode(tag, parse_special=True)
        if not ids:
            raise ValueError(f"thinking_temperature: {tag} does not encode to any token")
        return int(ids[-1])

    def think_close_seq(self) -> list[int]:
        """The closing tag spelled as ordinary tokens (`parse_special` off), for a
        model that writes the tag with its own pieces rather than one added special token."""
        return list(self.tok.encode(self._think_close_tag(), parse_special=False))

    @property
    def tok(self):
        if isinstance(self._tok, Lazy):
            self._tok = self._tok.get()
        return self._tok

    @tok.setter
    def tok(self, value) -> None:
        self._tok, self._literals, self._stop_ids, self._marks = value, None, None, None

    @property
    def marks(self) -> dict:
        """Control token id -> the mark the Detokenizer writes for it: the dialect's tags its reply parser reads by id."""
        if self._marks is None:
            marks = {}
            for tag in self.dialect.marked_controls:
                ids = self.tok.encode(tag, parse_special=True)
                if len(ids) != 1 or ids == self.tok.encode(tag, parse_special=False):
                    raise ValueError(f"the tokenizer has no control token {tag}, which this model's replies are read by")
                marks[ids[0]] = LITERAL_TAGS[tag]
            self._marks = marks
        return self._marks

    def as_written(self, text: str) -> str:
        """`text` as the reply parser reads the model's tokens of it (control tokens as their marks)."""
        if not self.marks:
            return text
        detok = Detokenizer(self.tok, self.marks)
        return "".join(detok.push(t) for t in self.tok.encode(text, parse_special=True))

    @property
    def stop_ids(self) -> set:
        """The token ids that end a reply."""
        if self._stop_ids is None:
            self._stop_ids = {t for s in self.dialect.stop_texts for t in self.tok.encode(s, parse_special=True)}
        return self._stop_ids

    @stop_ids.setter
    def stop_ids(self, value) -> None:
        self._stop_ids = value

    @property
    def template(self):
        if isinstance(self._template, Lazy):
            self._template = self._template.get()
        return self._template

    @template.setter
    def template(self, value) -> None:
        self._template = value

    @property
    def literals(self) -> dict:
        """Control texts that stay text inside a message."""
        if self._literals is None:
            self._literals = self.dialect.literal_tags(control_literals(self.tok))
        return self._literals

    @literals.setter
    def literals(self, value) -> None:
        self._literals = value

    def served_names(self) -> list[str]:
        """The model names a request may use: the one /v1/models lists, and the model file's own name."""
        names = [self.model]
        path = getattr(self.engine, "model_path", None)
        if isinstance(path, str) and path:
            names.append(path.replace("\\", "/").rsplit("/", 1)[-1])
        return names

    def __init__(self, engine: Engine, tokenizer, template: ChatTemplate, model_name: str = "xolotl",
                 vision: Vision | None = None, sampling_defaults: dict | None = None,
                 fit_max_tokens: bool = False, grammar: bool = GRAMMAR_DEFAULT, grammar_engine: bool = True,
                 dialect: Dialect | None = None, video_max_tokens: int = VIDEO_MAX_TOKENS,
                 more_samplers: bool = False, gbnf_grammar: bool = False):
        self.engine, self.model, self.vision = engine, model_name, vision
        # the tokenizer and the chat template may be `Lazy`: built by the first request that needs one (a start with
        # many models builds none), and so are the control texts read from the tokenizer
        self._tok, self._template, self._literals, self._marks = tokenizer, template, None, None
        self.dialect = dialect or dialect_for(None)      # how this model's prompts and replies are written
        if vision is not None:
            vision.hears_video = self.dialect.hears_video
        self.fit_max_tokens = fit_max_tokens          # clamp the output cap instead of a 400
        self.video_max_tokens = video_max_tokens      # one video's merged tokens over all its groups
        self.grammar = grammar                        # the `grammar` option: every tool or JSON request gets one
        self.grammar_engine = grammar_engine          # the engine understands the request key
        self.more_samplers = more_samplers            # --more-samplers on: requests may set the MORE_SAMPLERS keys
        # a request's own grammar needs --gbnf-grammar on and an engine started with --grammar
        self.gbnf_grammar = bool(gbnf_grammar and grammar_engine)
        self.sampling_defaults = dict(sampling_defaults or {})   # the model file's sampling defaults
        self.fifo = threading.Lock()
        self.live_place = threading.Lock()              # held by the one client of the live conversation (/v1/live)
        self.vram_cv = threading.Condition()            # guards the queued resize; new requests wait while one is queued
        self.vram_queued: dict | None = None            # POST /v1/vram not yet applied: {"reserve_mib": N | None}
        self.vram_applied: dict | None = None           # the last one applied: {"reserve_mib": ..., "at": ...}
        self.vram_error: str | None = None              # why the last queued one was refused by the engine
        self.vram_worker: threading.Thread | None = None
        self.stopping = threading.Event()               # set at shutdown: nothing starts the engine again
        self.embeddings = threading.local()           # this request's image embeddings file
        self.api_key = ""                              # when set, /v1/* requires it
        self.image_sources = ImageSources()             # --image-url-host and --image-dir; remote, as is any default
        self.images_lock = threading.Lock()
        self.images_waiting = 0                         # bytes of read images waiting for their turn to encode
        # put a non-default reasoning effort in a system turn before the answer so the cached prefix survives
        self.effort_end = False
        self.logs = LogBuffer()                         # server and engine output
        # origins allowed to call /v1/* (CORS; "*" = any); empty: no CORS headers
        self.cors_origins: list[str] = []
        self.max_payload = 256 << 20                     # the most a JSON request body may hold, in bytes
        # origins treated as the server's own page for the load/unload/VRAM controls (no wildcard)
        self.trusted_origins: list[str] = []
        # DNS-rebinding guard: extra Host names ("*" = any) and all names answered, set by serve()
        self.allowed_hosts: list[str] = []
        self.host_names: set[str] = set(LOOPBACK_NAMES)
        self.status = {"busy": False, "queued": 0}      # what the model is doing now
        self.rate = collections.deque(maxlen=RATE_SAMPLES)   # (time, generated) samples
        # parallel mode: each running request's own status and rate window; self.status shows the newest
        self.live_reqs: dict[int, tuple[dict, collections.deque]] = {}
        self.request_ctx = threading.local()            # .path, .model: the API path and model name of this request
        self.slot_last: dict[int, dict] = {}            # per slot: context held and draft counts of its last request
        self.waiting: dict[int, dict] = {}              # single stream: requests waiting for the turn
        self.best: dict[str, dict] = {}                 # fastest whole request of this engine: "decode", "prefill"
        self._best_gen = getattr(self.engine, "gen", 0)  # the engine process the figures came from
        self.pool_gpu = None
        self.history = collections.deque(maxlen=500)    # finished requests, newest last
        self.requests_done = 0                           # finished requests since start
        self.totals = {"prompt": 0, "reused": 0, "written": 0, "prompt_ms": 0.0, "decode_ms": 0.0}   # their sums
        from serve.prometheus import PromStats
        self.prom = PromStats()                          # latency histograms & finish/draft totals for /metrics
        self.totals_path = None                          # persistent counters file (None: this start only)
        self.cost_input_per_million = 0.0                # what a million input tokens costs (US dollars)
        self.cost_output_per_million = 0.0               # what a million output tokens costs
        self.cost_cache_write_per_million = None          # cache write rate (None: use input rate)
        self.cost_cache_hit_per_million = None             # cache hit rate (None: use input rate)
        self.last_timings = None                         # last request's timings
        self.last_request_at = None                      # last request start or finish
        self.started_at = time.time()
        self.totals_since = self.started_at
        self.status_lock = threading.Lock()
        self.monitor = Monitor(self)
        self.accounting = self
        self.live_lock = threading.Lock()               # one combined live line per LIVE_EVERY_S, whichever request is first
        self.live_at = 0.0
        # GPU sharing, all off by default: idle unload seconds, min free VRAM to load, a command run before loading
        self.idle_unload_s = 0
        self.idle_sleep_s = 0
        self.min_free_vram_mib = 0
        self.before_load = None
        self.vram_reserve = None                         # last POST /v1/vram reserve (None: the start's)
        self.reasoning_budget_tokens = 0                 # default thinking budget (0: none)
        self.reasoning_wrap_up_mode = "model"
        self.answer_room: str | int = "auto"             # answer reserve when thinking: "auto" or a fixed token count (0: none)
        self.reasoning_effort: str | None = None         # effort for a request that names none (None: the template's)
        self.thinking_loop_tokens = 256                  # one token repeated this often in the thinking ends it (0: off)
        self.thinking_max_codeblocks = 0                 # complete ``` code blocks in thinking before ending it (0: off)
        self.answer_loop_tokens = 0                      # as thinking_loop_tokens for the answer and its calls: ends the reply (0: off)
        self.force_call_on_reopen = False                # tools offered, no call or answer yet, and the model opens a second thinking block: close it and force a call
        self.anthropic_think_unasked = True               # "anthropic_thinking": "on_request" -> False
        self._stop_ids = None

    def loaded(self) -> bool:
        return not hasattr(self.engine, "alive") or self.engine.alive()

    _totals_broken = False   # disk errors: print once then stop trying

    def load_totals(self, pricing_cli: set[str] | None = None) -> None:
        """Read saved lifetime counters and pricing on startup.  Called once from server.py after
        totals_path and cost_* fields are set.  CLI flags win over the file: a pricing field is
        restored from the file only when the CLI did not explicitly set it."""
        if not self.totals_path:
            return
        from serve.totals import totals_load_file, totals_add_saved
        saved = totals_load_file(self.totals_path)
        if saved:
            with self.status_lock:
                snap = {"since": int(self.totals_since), "requests": self.requests_done, **self.totals}
                merged = totals_add_saved(snap, saved)
                for k in ("prompt", "reused", "written", "prompt_ms", "decode_ms"):
                    if k in merged:
                        self.totals[k] = merged[k]
                if "requests" in merged:
                    self.requests_done = merged["requests"]
                self.totals_since = merged["since"]
            cli_set = pricing_cli or set()
            field_to_cli = {"cost_input_per_million": "cost_in",
                            "cost_output_per_million": "cost_out",
                            "cost_cache_write_per_million": "cost_cache_write",
                            "cost_cache_hit_per_million": "cost_cache_hit"}
            for field, cli_name in field_to_cli.items():
                if cli_name in cli_set:
                    continue
                file_val = saved.get(field)
                if file_val is not None and isinstance(file_val, (int, float)):
                    setattr(self, field, float(file_val))

    def _save_totals(self) -> None:
        """Write the lifetime counters to disk after a request finishes.  Call with status_lock held."""
        if not self.totals_path or self._totals_broken:
            return
        from serve.totals import totals_write_file, totals_with_cost
        try:
            snap = {"since": int(self.totals_since), "requests": self.requests_done, **self.totals}
            totals_with_cost(snap, self.cost_input_per_million, self.cost_output_per_million,
                             self.cost_cache_write_per_million, self.cost_cache_hit_per_million)
            # Save the raw cache rates, not the resolved ones: a None rate stays null in the
            # file so it does not override "same as input" on reload.
            snap["cost_cache_write_per_million"] = self.cost_cache_write_per_million
            snap["cost_cache_hit_per_million"] = self.cost_cache_hit_per_million
            totals_write_file(self.totals_path, snap)
        except OSError as e:
            if not self._totals_broken:
                self._totals_broken = True
                print(f"[server] warning: could not write totals to {self.totals_path}: {e}", flush=True)

    def reasoning_budget(self, req, *, use_default: bool = True) -> int | None:
        """The request's thinking budget in tokens, or None (0 or less: none); ValueError for a non-integer.
        Several fields: reasoning_budget_tokens, thinking_budget_tokens, llama.cpp's reasoning_budget (-1: no cap;
        0 also turns thinking off, see frontend.llama_budget), then Anthropic's thinking.budget_tokens."""
        req = req if isinstance(req, dict) else {}
        value = req.get("reasoning_budget_tokens")
        if value is None:                               # llama.cpp's name for the same budget
            value = req.get("thinking_budget_tokens")
        if value is None:
            value = req.get("reasoning_budget")
        if value is None:                               # Anthropic's, which also names a level by its size
            thinking = req.get("thinking")
            value = thinking.get("budget_tokens") if isinstance(thinking, dict) else None
        if value is None:
            value = self.reasoning_budget_tokens if use_default else None
        if value is None:
            return None
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"reasoning_budget_tokens: expected a whole number (0 = none), not {value!r}")
        return value if value > 0 else None

    def with_defaults(self, sampling):
        """The request's sampling with the server's defaults in the fields it leaves out. A greedy request
        (temperature 0) takes no default penalty: its own penalties stay, a preset's would still move its argmax."""
        if not self.sampling_defaults:
            return sampling
        req_values = {k: v for k, v in (sampling or {}).items() if v is not None}
        defaults = self.sampling_defaults
        temp = req_values.get("temperature")
        if isinstance(temp, (int, float)) and not isinstance(temp, bool) and temp == 0:
            defaults = {k: v for k, v in defaults.items() if k not in GREEDY_DROPS}
        return {**defaults, **req_values}

    def answer_reserve(self, max_new: int) -> int:
        """The tokens of a thinking reply's cap `max_new` kept for its answer (0: none)."""
        if self.answer_room == "auto":
            if max_new < ANSWER_ROOM_MIN_CAP:
                return 0
            return min(max(ANSWER_RESERVE_MIN, max_new // 4), max_new // 2)
        if self.answer_room > 0:
            return min(self.answer_room, max_new - 1)          # thinking keeps at least one token
        return 0

    def wrap_up_text(self) -> str:
        return "" if self.reasoning_wrap_up_mode == "bare" else self.dialect.reasoning_wrap_up

    def wrap_up_cost(self) -> int:
        """The tokens of the wrap-up the server writes when thinking reaches its budget."""
        wrap_up = self.wrap_up_text()
        return len(self.tok.encode(wrap_up + self.dialect.answer_lead, parse_special=True)) if wrap_up else 0

    def wrap_up_fits(self, max_new: int) -> bool:
        """Whether a cap `max_new` holds the wrap-up past its answer's reserve; a smaller cap closes the thinking with
        the bare close."""
        return max_new - self.answer_reserve(max_new) - self.wrap_up_cost() >= 1

    def answer_budget(self, req, max_new: int, budget: int | None) -> int | None:
        """Limit thinking to leave answer space; an explicit non-positive request budget opts out. The wrap-up written
        at the limit is the thinking's: it comes out of the thinking's share, so the answer keeps its whole reserve."""
        reserve = self.answer_reserve(max_new)
        if not reserve:
            return budget
        request_budget = self.reasoning_budget(req, use_default=False)
        # None also means an absent field: distinguish it from an explicit opt-out.
        req = req if isinstance(req, dict) else {}
        thinking = req.get("thinking")
        explicit = any(req.get(k) is not None for k in ("reasoning_budget_tokens", "thinking_budget_tokens", "reasoning_budget")) \
            or isinstance(thinking, dict) and thinking.get("budget_tokens") is not None
        if explicit and request_budget is None:
            return budget
        room = max_new - reserve
        if self.wrap_up_fits(max_new):
            room -= self.wrap_up_cost()
        if budget is None or budget > room:
            print(f"[server] thinking budget {room} tokens, output cap {max_new} (answer-room {self.answer_room})",
                  flush=True)
            return room
        return budget
