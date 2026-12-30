"""OpenAI, Anthropic and Responses endpoints over engines that map token ids to tokens, one model loaded at a time.

    xolotl serve --model FILE.xolotl [--alias NAME] [--host H] [--port P] [--gpu 0,1] [--api-key KEY] ...
    xolotl serve FILE.xolotl [--vision dynamic] ... --gpu-plan  (one JSON plan, no API listener)
    python -m serve.server --model FILE.xolotl --engine-bin bin/xolotl ...
    python -m serve.server --config config.json          (each entry of its "models" is one model)
    python -m serve.server --mock-engine --port 8080

The engine boundary is `Engine.generate(prompt_ids, max_new, sampling, cancel)` -> token ids. ProcessEngine keeps
one `xolotl --serve` process resident; MockEngine is a scripted stand-in for tests. Prompts that do not fit the
context are rejected with a 400, never truncated.
"""
from __future__ import annotations

import faulthandler
import json
import math
import os
import secrets
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path

if sys.version_info < (3, 12):
    print("[server] error: Python 3.12 or newer is required", file=sys.stderr)
    raise SystemExit(2)

faulthandler.enable()   # a segfault leaves a Python traceback on stderr, before the serve imports can crash too

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # also runnable as a script
from serve import ROOT, service  # noqa: E402
from serve.config import (build_parser, check_engine_flags,  # noqa: E402
                          engine_flags_of, grammar_words, model_line, model_settings, more_samplers_on, settings_view,
                          sampling_defaults_from_config, sampling_items, shared_line, slots_text,
                          start_items, with_spec)
from serve.engine import process as engine_process  # noqa: E402
from serve.engine import lifeline  # noqa: E402
from serve.engine import suspend  # noqa: E402
from serve.engine.errors import EngineStartError  # noqa: E402
from serve.engine.image_source import image_sources_of  # noqa: E402
from serve.engine.flags import flag_int, flag_value  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.process import ProcessEngine  # noqa: E402
from serve.engine.vision import (EngineVision, Vision, check_gpu, child_env, engine_args, flag_refused, gpu_card_name,  # noqa: E402
                                 VIDEO_MAX_TOKENS, gpu_text, gpus_in_play, live_card, model_plan, vision_card, vision_env, vision_item)
from serve.models import dialect_for  # noqa: E402
from serve.handler import Server, serve  # noqa: E402
from serve.security import (LOOPBACK_NAMES, allowed_hosts_of, api_key_from_file, api_key_of,  # noqa: E402
                            exposed_without_key, lan_addresses, origins_of, url_host)
from serve.router import Router  # noqa: E402
from serve.startup import Registry, Shared  # noqa: E402
from serve.service_sleep import meminfo_mib  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.engine.progress import load_progress                             # noqa: E402
from serve.util.logbuf import ColorStream, LogBuffer, TeeStream, tail_file  # noqa: E402
from serve.util.loglevel import ERR, WARN, LevelReader                     # noqa: E402
from serve.util.console import LEGEND, tagged  # noqa: E402
from serve.util.lazy import Lazy  # noqa: E402
from serve.util.parallel import parallel_map  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402


SWAP_START_TRIES = 2      # a swap's load: a second try for VRAM still being released, not a third for clients to wait on


class ModelError(Exception):
    """One model's checks failed: the server goes on without it, and says why."""


def fail(msg: str) -> None:
    """Print a startup error and exit with status 2."""
    print(f"[server] error: {msg}", file=sys.stderr)
    raise SystemExit(2)


def warn_tight_ram(arena_mib) -> None:
    """Warn at start when less than ~6 GB of RAM is left beside the expert arena (INFO arena_mib)."""
    if not isinstance(arena_mib, int) or arena_mib <= 0:
        return
    try:
        import psutil
        total = psutil.virtual_memory().total
    except Exception:  # noqa: BLE001 - psutil is optional here
        return
    left = total / 2**30 - arena_mib / 1024
    if left < 6:
        print(tagged("warning", f"low RAM: {left:.1f} of {total / 2**30:.0f} GB left after experts"), flush=True)


def grammar_entry(on: bool, cli: list[str], used: list[str]) -> tuple[bool, str] | None:
    """(on, origin) for the startup line when the command line or the config file set grammar; None for the default."""
    names = ("--grammar", "--no-grammar")
    origin = "cli" if any(w in names for w in cli) else "config" if any(w in names for w in used) else ""
    return (on, origin) if origin else None


def open_when_ready(svc, url, now=False, opener=None):
    """Open the page once, after the first weights load; at once when no load is under way (mock, lazy)."""
    if opener is None:
        import webbrowser
        opener = webbrowser.open
    if now:
        opener(url)
        return
    done, previous = [], svc.on_loaded

    def loaded():
        if previous is not None:
            previous()
        if not done:
            done.append(1)
            opener(url)
    svc.on_loaded = loaded


def check_listener(host: str, port: int, flag: str) -> None:
    """Probe the same socket the server uses, including its address family and bind options."""
    if not 0 <= port <= 65535:
        raise ValueError(f"{flag} {port} must be between 0 and 65535")
    Server((host, port), BaseHTTPRequestHandler).server_close()


def check_web_listener(a) -> str:
    """Check the page's own listener when configured and return its bind address, for both serve and doctor."""
    if a.web_host is not None and a.web_port is None:
        raise ValueError("--web-host needs --web-port N")
    if a.web_port == a.port:
        raise ValueError("--web-port must differ from --port")
    web_host = a.web_host or "127.0.0.1"                # the page stays on this PC unless --web-host says otherwise
    if a.web_port is not None:
        try:                                             # fail fast if the web port is taken
            check_listener(web_host, a.web_port, "--web-port")
        except OSError:
            raise ValueError(f"port {a.web_port} is in use (--web-port N)") from None
    return web_host


def model_file_problems(settings) -> list[str]:
    """One plain line for each configured model whose file is missing, a directory or unreadable (the same paths the
    engine is given: relative ones are already resolved against the config file)."""
    out = []
    for i, (m, *_rest) in enumerate(settings):
        if not m.model or not m.engine_bin or (m.mock_engine and m.config):
            continue
        if m.config:
            who = f"model '{m.alias}'" if m.alias else f"models[{i}]"
            where = f' (the "model" key in {Path(m.config).name})'
        else:
            who, where = "model", " (--model)"
        if os.path.isdir(m.model):
            why = f"{m.model} is a directory, not a model file"
        elif not os.path.exists(m.model):
            why = f"file not found: {m.model}"
        else:
            try:
                with open(m.model, "rb"):
                    continue
            except OSError as e:
                why = f"can't read {m.model}: {e.strerror or e}"
        out.append(f"{who}: {why}{where}")
    return out


def pool_plans(engine_bin, model, gpu, words) -> list[dict]:
    """Resolve each replica as a single-GPU engine, including CUDA visibility and model flag validation."""
    requested = gpu_text(gpu)
    if requested == "all":
        first = model_plan(engine_bin, model, "0", words)
        count = first.get("visible_count", 0)
        if count < 2:
            raise ValueError("gpu-mode pool: gpu all needs two or more visible GPUs")
        plans = [first] + [model_plan(engine_bin, model, str(i), words) for i in range(1, count)]
    else:
        plans = [model_plan(engine_bin, model, card.strip(), words) for card in requested.split(",")]
    cards = [plan["cards"][0] for plan in plans]
    identities = [card["smi"] if card["smi"] >= 0 else card["token"] for card in cards]
    if len(set(identities)) != len(cards):
        raise ValueError("gpu-mode pool: GPU selections must refer to distinct physical GPUs")
    return plans


def replica_configs(cfg: dict) -> list[dict]:
    """Give each replica its own CUDA view, engine log and disk conversation cache."""
    if "pool_plans" not in cfg:
        return [cfg]
    share = f"pool-{os.getpid()}-{secrets.token_hex(6)}"
    replicas = []
    cards = cfg.get("max_running_cards")                # per-card slot counts, checked in check_model
    for i, plan in enumerate(cfg["pool_plans"]):
        card = plan["cards"][0]
        suffix = f"gpu-{card['smi'] if card['smi'] >= 0 else card['visible']}"
        log = Path(cfg["log"])
        args = cfg["args"] + ["--gpu", "0"]
        if cards:
            # this card's own slot count in place of the shared (largest) one
            args = list(args)
            if "--max-running" in args:
                args[args.index("--max-running") + 1] = str(cards[i])
            else:
                args += ["--max-running", str(cards[i])]
        where = flag_value(args, "--conversation-cache-dir")
        if where:
            args += ["--conversation-cache-dir", str(Path(where) / suffix)]
        replicas.append({**cfg, "gpu": plan["devices"], "gpu_smi": [card["smi"]], "args": args,
                         "ram_table_share": share,
                         "log": str(log.with_stem(f"{log.stem}-{suffix}")),
                         "start_lines": plan.get("notes") or [],
                         "items": [*cfg["items"], f"pool replica {suffix}"]})
    return replicas


def pack_model(a) -> bool:
    """Whether the model is a pack the engine loads (the scripted engine of a config file reads no model files)."""
    return bool(a.model) and not (a.mock_engine and a.config)


def check_settings(a, file_engine: list[str], cli_engine: list[str]) -> None:
    """What one configured model's settings alone say, with no engine and no file read; fail() for what stops the start."""
    try:
        check_gpu(a.gpu, a.gpu_mode, a.gpu_share)
    except ValueError as e:
        fail(str(e))
    pool = gpu_text(a.gpu_mode) == "pool"
    if pool and a.mock_engine:
        fail("gpu-mode pool needs the engine, not --mock-engine")
    if not a.mock_engine and not (a.model and a.engine_bin):
        fail("the server needs --model and the engine binary: run it as xolotl serve --config FILE (or --mock-engine)")
    if (file_engine or cli_engine) and not a.model:
        fail("engine flags need --model")
    if "--gpu-plan" in file_engine:
        fail(f"--config {a.config}: --gpu-plan is a command-line dry run for one explicit model")
    if pack_model(a):
        if not a.engine_bin:
            fail("--model needs --engine-bin BINARY")
        try:                                            # no engine to ask yet: the words that are never engine flags
            check_engine_flags(file_engine, None, f"--config {a.config}")
            check_engine_flags(cli_engine, None, "command line")
        except ValueError as e:
            fail(str(e))


def plan_of(a, file_engine: list[str], cli_engine: list[str]):
    """The engine's gpu plan for a model (see model_plan), or the ValueError it gave; None for a model with no engine to
    ask. It runs the engine, so the models' plans are asked for at once."""
    if not pack_model(a) or a.mock_engine:
        return None
    try:
        if gpu_text(a.gpu_mode) == "pool":
            return pool_plans(a.engine_bin, a.model, a.gpu, file_engine + cli_engine)
        return model_plan(a.engine_bin, a.model, a.gpu, file_engine + cli_engine, a.gpu_mode, a.gpu_share)
    except ValueError as e:
        return e


def print_gpu_plan(settings) -> int:
    """Print the native engine's plan for an explicit one-model serving command before opening the API listener."""
    a, _, file_engine, cli_engine = settings[0]
    if a.config or a.mock_engine or not a.model or gpu_text(a.gpu_mode) == "pool":
        fail("--gpu-plan needs one explicit --model, without --config, --mock-engine or --gpu-mode pool")
    if a.max_running_cards:
        fail("--gpu-plan takes one --max-running count for this model")
    problems = model_file_problems(settings)
    if problems:
        fail(problems[0])
    words = [word for word in cli_engine if word != "--gpu-plan"]
    check_settings(a, file_engine, words)
    words = ["--serve", *words]
    if a.vision != "off":
        words.append("--vision" if a.vision == "dynamic" else "--vision-external")
    try:
        answer = model_plan(a.engine_bin, a.model, a.gpu, words, a.gpu_mode, a.gpu_share)
    except ValueError as e:
        fail(str(e))
    print(json.dumps(answer))
    return 0


def check_model(a, file_engine: list[str], cli_engine: list[str], used_argv: list[str], known, plan) -> dict:
    """What one configured model's file and flags imply, by the engine's own rules and without loading anything: its
    `plan` (plan_of) is the engine's answer. ModelError for what keeps the model from starting."""
    cfg = {}                                            # what the model file implies
    lines = cfg["start_lines"] = []                     # printed with the model's other lines once all are checked
    pack = pack_model(a)
    if pack:
        from serve.engine import modelfile
        try:
            check_engine_flags(file_engine, known, f"--config {a.config}")
            check_engine_flags(cli_engine, known, "command line")
        except ValueError as e:
            raise ModelError(str(e)) from None
        mode = a.vision
        spec = modelfile.ModelSpec(a.model, alias=a.alias, gpu=a.gpu,
                                   vision=False if a.mock_engine or mode == "off" else mode,
                                   engine_words=tuple(file_engine + cli_engine),
                                   vision_exe=a.vision_exe)
        try:
            cfg.update(modelfile.model_config(spec, a.engine_bin))
        except (OSError, ValueError, KeyError) as e:
            raise ModelError(f"{a.model}: {e}") from None
        if not a.mock_engine:
            # the engine's own choice and its own flag rules, printed once here; the engine then sees only these cards,
            # main first
            if isinstance(plan, ValueError):
                from serve.config import engine_groups
                groups = engine_groups(file_engine + cli_engine)
                kv = next((v for k, *v in reversed(groups) if k == "--kv"), [])
                hint = f" (requested --kv {kv[0]})" if kv else ""
                raise ModelError(f"{a.model}: {plan}{hint}")
            if isinstance(plan, list):
                cfg["pool_plans"], plan = plan, plan[0]
            # a per-card slot list ("max-running": "16,8") is a pool setting: one count per replica, in gpu order
            cards = getattr(a, "max_running_cards", None)
            if isinstance(cards, list) and cards:
                if "pool_plans" not in cfg:
                    raise ModelError(f"{a.model}: max-running {','.join(map(str, cards))}: one count per card needs "
                                     "gpu-mode pool; other modes take one number")
                if len(cards) != len(cfg["pool_plans"]):
                    raise ModelError(f"{a.model}: max-running names {len(cards)} counts for "
                                     f"{len(cfg['pool_plans'])} pool cards: give one per card, in the order of gpu")
                cfg["max_running_cards"] = list(cards)
            card = vision_card(mode)
            if card is not None:                       # a numbered sidecar card: the engine's sm_120 rule is the
                if gpu_card_name(card) is None:        # engine's; the sidecar is its own build and says whether
                    raise ModelError(f"vision: GPU {card} is not found by nvidia-smi")   # the sidecar checks the card itself
            for note in plan.get("notes") or []:
                lines.append(f"[server] {note}")
            if plan.get("warning"):
                lines.append(f"[server] warning: {plan['warning']}")
            cfg["gpu"] = plan["devices"]
            cfg["spec"] = plan.get("spec")
            cfg["kv"] = plan.get("kv")                          # the model's --kv formats, if it takes the flag
            cfg["gpu_smi"] = [c.get("smi", -1) for c in plan.get("cards") or []]
            if "pool_plans" not in cfg:
                cfg["args"] += ["--gpu", ",".join(str(i) for i in range(len(plan.get("cards") or [])))]
                for flag, value in (("--gpu-mode", gpu_text(a.gpu_mode)), ("--gpu-share", gpu_text(a.gpu_share))):
                    if value:
                        cfg["args"] += [flag, value]
                live_card(cfg)
    for flag in a.skipped:
        lines.append(tagged("engine", f"{flag[2:]} from the top level: this model has no such flag, skipped"))
    cfg["items"] = start_items(file_engine, cli_engine,
                               grammar_entry(a.grammar, sys.argv[1:], used_argv), a.debug) if pack and not a.mock_engine else []
    cfg["items"] = with_spec(cfg["items"], cfg.get("spec"))
    if a.alias and not pack:
        cfg["model_name"] = a.alias
    if not cfg.get("model_name") and a.model:
        cfg["model_name"] = Path(a.model).name
    return cfg


TOKENIZER_NEEDED = ("vocab.json", "merges.txt", "token_type.json")


def merge_lines(raw: bytes) -> list[str]:
    """The merges of a model file's merges.txt, one per line; a file written with CRLF reads like one written with LF."""
    return raw.decode("utf-8").replace("\r\n", "\n").split("\n")


def tokenizer_of(files: dict):
    """The tokenizer the files describe: the byte one for none."""
    if "vocab.json" not in files:
        return ByteTokenizer()
    import tokenizer as ST
    vocab = json.loads(files["vocab.json"].decode("utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    merges = merge_lines(files["merges.txt"])
    types = json.loads(files["token_type.json"])
    pre = json.loads(files["tokenizer.json"].decode("utf-8")).get("pre", "qwen35") if "tokenizer.json" in files else "qwen35"
    return ST.Tokenizer(tokens, merges, types, pre=pre)


def drop_sidecar_vision(cfg: dict) -> None:
    """Only a sidecar encoder holds VRAM before the first request; `dynamic` encodes inside the engine, which the
    request loads first anyway."""
    if not cfg.get("vision") or cfg["vision"].get("mode") == "dynamic":
        return
    print(tagged("warning", "lazy loading drops a sidecar image encoder, vision off; --vision dynamic stays on"), flush=True)
    del cfg["vision"]


def engine_echo(engine):
    """The tail callback that repeats the engine log's warnings and errors (and the indented lines of an error's
    report) in the server window once the engine is ready; what it wrote while loading is the load bars' business."""
    level = LevelReader()
    in_err_block = False

    def echo_engine_line(text: str, end_pos: int) -> None:
        nonlocal in_err_block
        lvl = level.read(text)
        if lvl == ERR:
            in_err_block = True
            echo = True
        elif in_err_block and text.startswith(("  ", "\t")) and text.strip():
            echo = True
        else:
            in_err_block = False
            echo = lvl == WARN
        if echo and getattr(engine, "known_ctx", 0) > 0 and not engine.loading and end_pos > getattr(engine, "log_ready_pos", 0):
            out = getattr(sys.stdout, "_stream", sys.stdout)
            out.write(text.rstrip() + "\n")
            out.flush()

    return echo_engine_line


def debug_gap_words(debug: bool, known, margs: list[str]) -> list[str]:
    """The engine words --debug adds to turn the engine's decode-gap warnings on: none when the engine does not know
    the flag or the model's own args already carry one."""
    if not debug or known is None or "--gap-warnings" not in known:
        return []
    return [] if any(w == "--gap-warnings" or w.startswith("--gap-warnings=") for w in margs) else ["--gap-warnings"]


def debug_trace_words(debug: bool, known, margs: list[str]) -> list[str]:
    """The engine words --debug adds to turn the engine's flight recorder on: none when the engine does not know
    the flag or the model's own args already carry one."""
    if not debug or known is None or "--trace-ring" not in known:
        return []
    return [] if any(w == "--trace-ring" or w.startswith("--trace-ring=") for w in margs) else ["--trace-ring"]


def build_model(a, cfg: dict, logs, multi: bool, known) -> Service:
    """The Service of one checked model, unloaded. With several models a numbered vision sidecar waits for its model's
    turn too."""
    from serve.engine import modelfile
    files = cfg.get("tokenizer")
    if files is None:                                   # the mock engine: a directory, or the byte tokenizer without one
        tdir = Path(a.tokenizer)
        files = {n: (tdir / n).read_bytes() for n in modelfile.TOKENIZER_SECTIONS if (tdir / n).exists()}
    if not a.mock_engine:
        missing = [n for n in TOKENIZER_NEEDED if n not in files]
        if missing:                                     # the tokenizer is built at the first request: a pack without
            raise ModelError(f"tokenizer missing: {', '.join(missing)}" if cfg.get("tokenizer") is not None
                             else f"tokenizer missing: {a.tokenizer}/vocab.json")   # one fails here instead
        try:
            import tokenizer  # noqa: F401  # the same goes for a package the tokenizer imports
        except ModuleNotFoundError as e:
            raise ModelError(f"the tokenizer needs the Python package {e.name} "
                             f"(`uv sync` in {ROOT})") from None
        tok = Lazy(lambda: tokenizer_of(files))
    else:
        tok = tokenizer_of(files)
    has_grammar = False
    more_samplers, gbnf_grammar = a.more_samplers == "on", a.gbnf_grammar == "on"
    if not a.mock_engine:
        vision = None
        env = child_env(cfg)
        sampling_defaults = {**sampling_defaults_from_config(cfg), **a.sampling_launch}
        if a.lazy and not multi:
            drop_sidecar_vision(cfg)
        shown = [x for x in cfg["items"] if x not in cfg.get("shared_items", ())]
        shown += sampling_items(sampling_defaults) + [x for x in [vision_item(cfg.get("vision"), cfg)] if x]
        from serve.config import unfiltered_penalty
        if unfiltered_penalty(sampling_defaults):
            print(tagged("warning", f"{cfg['model_name']} repetition penalty without a tail filter can degrade "
                         "sampled text. Try --top-p 0.95 or --top-k 40."), flush=True)
        print(model_line(cfg["model_name"], cfg.get("name_width", 0), shown), flush=True)
        for line in cfg["start_lines"]:
            print(line, flush=True)
        if cfg.get("vision"):
            mode = cfg["vision"].get("mode")
            if mode == "dynamic":
                vision = EngineVision({**cfg["vision"], "media_cache": a.media_cache, "cache_mib": a.vision_cache_mib})
            else:
                vision = Vision({**cfg["vision"], "cache_mib": a.vision_cache_mib}, log=cfg.get("log"), env=vision_env(env, mode), start=not multi)
        if a.lazy and not multi:
            print(tagged("model", "unloaded, the first request loads it"), flush=True)
        has_grammar = known is not None and "--grammar" in known
        if a.grammar and not has_grammar:
            print(tagged("warning", "grammar is on but this engine has no --grammar; requests go without one"), flush=True)
        gwords = grammar_words(known)
        if not more_samplers and more_samplers_on(sampling_defaults):
            raise ModelError("--more-samplers is off: a default that sets " + ", ".join(more_samplers_on(sampling_defaults))
                             + " needs --more-samplers on")
        if more_samplers and (known is None or "--more-samplers" not in known):
            print(tagged("warning", "--more-samplers is on but this engine has no --more-samplers; a request that sets "
                         "one is refused"), flush=True)
            more_samplers = False
        if more_samplers:
            gwords += ["--more-samplers", "on"]
        if gbnf_grammar and not has_grammar:
            print(tagged("warning", "--gbnf-grammar is on but this engine has no --grammar; a grammar request gets a 400"),
                  flush=True)
        cdir = flag_value(engine_args(cfg), "--conversation-cache-dir")
        cmib = flag_value(engine_args(cfg), "--conversation-cache-disk-mib") or "0"
        if cdir and cmib != "0" and a.debug:
            print(tagged("disk", f"conversations={cdir} disk-mib={cmib}"), flush=True)
        # --debug turns the engine's decode-gap warnings and flight recorder on, unless the model's args carry one
        margs = engine_args(cfg)
        gwarn_words = debug_gap_words(a.debug, known, margs) + debug_trace_words(a.debug, known, margs)
        # always built unloaded: the load itself is the lazy path's, started by the caller instead of by a request
        engine = ProcessEngine(cfg["engine_bin"], margs + gwords + gwarn_words, log=cfg.get("log"), env=env, lazy=True)
        if cfg.get("log"):                              # follow the engine's log file
            print(f"[server] engine log: {cfg['log']}", flush=True)
            echo_engine_line = engine_echo(engine)
            threading.Thread(target=tail_file, args=(logs, cfg["log"], "eng"),
                             kwargs={"on_line": echo_engine_line,
                                     "skip": lambda line: load_progress(line) is not None}, daemon=True).start()
        else:
            ProcessEngine.stderr_sink = lambda line: logs.add("eng", line)
        if isinstance(vision, EngineVision):
            vision.attach(engine)
    else:
        engine, vision, sampling_defaults = MockEngine(tok, a.script or [
            "Thinking about it.</think>\n\nHello from the mock engine."], batch=a.max_running or 0), None, dict(a.sampling_launch)
        has_grammar = True
    # the model's exported template, else the bundled one
    template = files["chat_template.jinja"].decode("utf-8") if "chat_template.jinja" in files else \
        (ROOT / "serve/chat_template.jinja").read_text(encoding="utf-8")
    dialect = dialect_for(cfg.get("arch"), template, cfg.get("chat_protocol"))
    if cfg.get("tokenizer") is not None and "chat_template.jinja" not in files and dialect.uses_template_source:
        print(tagged("model", f"{cfg.get('model_name', 'xolotl')}: no chat template in pack; using bundled template"), flush=True)
    svc = Service(engine, tok, Lazy(lambda: dialect.template(template)),
                  model_name=cfg.get("model_name", "xolotl"), vision=vision,
                  sampling_defaults=sampling_defaults, fit_max_tokens=a.fit_max_tokens, grammar=a.grammar,
                  grammar_engine=bool(a.mock_engine or has_grammar), dialect=dialect,
                  video_max_tokens=a.video_max_tokens or dialect.video_max_tokens or VIDEO_MAX_TOKENS,
                  more_samplers=more_samplers, gbnf_grammar=gbnf_grammar)
    svc.logs = logs
    svc.idle_unload_s = a.idle_unload or 0
    svc.idle_sleep_s = a.idle_sleep or 0
    svc.min_free_vram_mib = a.min_free_vram_mib or 0
    svc.reasoning_budget_tokens = a.reasoning_budget_tokens or 0
    svc.reasoning_wrap_up_mode = a.reasoning_wrap_up
    svc.answer_room = a.answer_room
    svc.reasoning_effort = a.reasoning_effort
    svc.thinking_loop_tokens = a.thinking_loop_tokens
    svc.thinking_max_codeblocks = a.thinking_max_codeblocks
    svc.answer_loop_tokens = a.answer_loop_tokens
    svc.force_call_on_reopen = a.force_call_on_reopen
    svc.gpu_indices = gpus_in_play(cfg, engine_args(cfg) if not a.mock_engine else [])   # the cards /metrics reads
    svc.gpu_index = svc.gpu_indices[0]
    svc.vision_card = vision_card(cfg["vision"].get("mode")) if cfg.get("vision") else None   # a numbered sidecar's card
    svc.kv_formats = cfg.get("kv")
    # what the console's model menu shows: the cards and whether it reads video, and in its tooltip the KV type and slots;
    # the cards' nvidia-smi numbers name them for the chat's Salty
    svc.card = {k: v for k, v in {"gpus": len(svc.gpu_indices), "gpu_ids": list(svc.gpu_indices),
                                  "kv": flag_value(engine_args(cfg), "--kv") if not a.mock_engine else None,
                                  # with per-card counts the pool's slots are their sum, not the largest
                                  "slots": sum(cfg["max_running_cards"]) if isinstance(cfg.get("max_running_cards"), list)
                                  else (a.max_running or None),
                                  "video": vision is not None and bool(dialect.video_pad)}.items() if v}   # reads video, known before a load
    if multi:
        svc.start_tries = SWAP_START_TRIES
    return svc


def check_models(services: list[Service], pools: dict[Service, list[Service]] | None = None) -> None:
    """Refuse aliases that answer for two entries, and one conversation folder shared by two: each model's chats keep
    their own budget. The model file's name is a request route too (docs/configuration/models.md), not an identity:
    several profiles of one file each have their own alias, so only the alias is checked here. ModelError names the
    last of the models given, the one that clashes with those before it."""
    pools = pools or {}
    seen: dict[str, Service] = {}
    folders: dict[str, str] = {}
    for svc in services:
        if seen.setdefault(svc.model, svc) is not svc:
            raise ModelError(f"--config: {svc.model!r} names two models: give each its own alias")
        for replica in pools.get(svc, [svc]):
            args = getattr(replica.engine, "spawn", (None, []))[1]
            where = flag_value(args, "--conversation-cache-dir")
            if where and (flag_value(args, "--conversation-cache-disk-mib") or "0") != "0" and \
                    folders.setdefault(where, svc.model) != svc.model:
                raise ModelError(f"--config: {svc.model} and {folders[where]} share the conversation folder {where}: give each its own")


RAM_FLOOR_BEAT_MIB = 1024    # kept free above the engines' own RAM reserve while models are parked
RAM_RESERVE_DEFAULT_MIB = 2048


def check_model_cache(a, models: int) -> None:
    """The model cache's setting against the options and the number of models; fail() for one that cannot work."""
    if a.model_cache_mib < 0:
        fail(f"--model-cache-mib {a.model_cache_mib} must be 0 (off) or more")
    if not a.model_cache_mib:
        return
    if models < 2:
        fail("--model-cache-mib parks a model when the router switches to another: it needs two or more models in --config")
    if a.mock_engine:
        fail("--model-cache-mib needs the engine, not --mock-engine")
    if not suspend.available():
        fail("--model-cache-mib needs the driver's process suspend, which is Linux only: it parks a model as an engine "
             "asleep in RAM (idle-sleep uses the same)")


def check_router_limits(a) -> None:
    """The router's own settings, before the server listens; fail() for one out of range."""
    if a.max_loaded_models < 1:
        fail(f"--max-loaded-models {a.max_loaded_models} must be at least 1")
    if a.max_queue < 0:
        fail(f"--max-queue {a.max_queue} must be 0 (no limit) or more")
    if not (a.queue_timeout >= 0 and math.isfinite(a.queue_timeout)):
        fail(f"--queue-timeout {a.queue_timeout} must be 0 (no limit) or more seconds")


def co_resident_refusal(max_loaded: int, cards: dict[str, frozenset]) -> str | None:
    """Why `max-loaded-models` above 1 cannot work with these models (name -> the cards it uses), or None. Two loaded
    models never share a card: no engine setting caps what an engine takes of a card's VRAM, so a second engine on it
    would take what the first needs. With no two models on separate cards, a second one could never load beside the first."""
    if max_loaded < 2:
        return None
    names = list(cards)
    if any(not cards[x] & cards[y] for i, x in enumerate(names) for y in names[i + 1:]):
        return None
    used = ",".join(str(c) for c in sorted(set().union(*cards.values())))
    return (f"--max-loaded-models {max_loaded}: no two models run on separate cards (GPU {used}), and two loaded models "
            f"never share a card, as no engine setting caps a model's VRAM; give the models separate cards (\"gpu\") "
            f"or leave the setting at 1")


def model_cache_plan(a, services: list[Service]) -> tuple[int, int]:
    """The model cache's budget and RAM floor in MiB, from the options and the models' own `ram-reserve-mib`; (0, 0) when
    off. The floor is the highest reserve of any model and a margin, so the cache ends a parked model before the
    engines' own RAM guard acts. A setting that cannot work stops the start."""
    check_model_cache(a, len(services))
    if not a.model_cache_mib:
        return 0, 0
    reserves = [flag_int(getattr(s.engine, "spawn", (None, []))[1], "--ram-reserve-mib") for s in services]
    reserve = max(RAM_RESERVE_DEFAULT_MIB if r is None else r for r in reserves)
    floor, total = reserve + RAM_FLOOR_BEAT_MIB, meminfo_mib("MemTotal")
    if total is not None and a.model_cache_mib > total - floor:
        fail(f"--model-cache-mib {a.model_cache_mib} is more than this machine can park: {total} MiB of RAM, "
             f"{floor} MiB of it kept free (ram-reserve-mib {reserve})")
    print(tagged("parking", f"up to {a.model_cache_mib} MiB of switched-away models, least recently used out first; "
                            f"ends one when RAM available drops under {floor} MiB"), flush=True)
    return a.model_cache_mib, floor


def _use_utf8_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def configured_max_context(cli: list[str], file: list[str]) -> int:
    """The configured --max-context: the command line wins, including an explicit 0; 0 when none is given."""
    value = flag_int(cli, "--max-context")
    if value is None:
        value = flag_int(file, "--max-context")
    return 0 if value is None else value


def main() -> int:
    _use_utf8_streams()
    ap = build_parser()
    engine_bin = ap.parse_known_args(sys.argv[1:])[0].engine_bin
    try:                                                # the engine's say on each flag comes with the registration below
        settings = model_settings(ap, sys.argv[1:])
    except ValueError as e:
        fail(f"--config: {e}")
    if "--gpu-plan" in settings[0][3]:
        return print_gpu_plan(settings)
    a = settings[0][0]                                  # the options every model shares read the same in each
    multi = len(settings) > 1
    service.DEBUG, engine_process.REQUEST_LINES = a.debug, a.request_lines
    logs = LogBuffer()                                  # this process's and the engine's output
    sys.stdout, sys.stderr = (TeeStream(ColorStream.wrap(sys.stdout), logs, "srv"),
                              TeeStream(ColorStream.wrap(sys.stderr), logs, "srv"))
    print(tagged("legend", LEGEND), flush=True)          # first line, so the key precedes every value
    problems = model_file_problems(settings)
    for line in problems:
        print(f"[server] error: {line}", file=sys.stderr)
    if problems:
        return 2
    # everything the settings alone can say is checked before the server listens, so a bad start exits at once; what
    # needs the engine is checked after, while the page is already up
    for m, _, file_engine, cli_engine in settings:
        check_settings(m, file_engine, cli_engine)
    aliases = [m[0].alias for m in settings if m[0].alias]
    for alias in aliases:
        if aliases.count(alias) > 1:
            fail(f"--config: {alias!r} names two models: give each its own alias")
    check_model_cache(a, len(settings))
    check_router_limits(a)
    if (a.image_url_host or a.image_dir) and not a.mock_engine and all(m[0].vision == "off" for m in settings):
        fail("--image-url-host and --image-dir need --vision (image input is off)")
    try:
        image_sources = image_sources_of(a.image_url_host, a.image_dir, a.image_remote_only)
    except ValueError as e:
        fail(str(e))
    shared = Shared(logs)
    shared.image_sources = image_sources
    shared.settings_view = settings_view(a.config, sys.argv[1:])
    used_argv = settings[0][1]
    if any(x == "--api-key" and i + 1 < len(used_argv) and not used_argv[i + 1].strip() or x.strip() == "--api-key="
           for i, x in enumerate(used_argv)):
        # an empty key would silently disable authentication
        print("[server] error: --api-key is empty (give a key, or leave it out)", file=sys.stderr)
        return 2
    if a.max_payload_mib < 1:
        fail(f"--max-payload-mib {a.max_payload_mib} must be at least 1")
    shared.max_payload = a.max_payload_mib << 20
    shared.health_loading_503 = a.health_loading == "503"
    if a.api_key_file:
        if a.api_key:
            print("[server] error: give --api-key or --api-key-file, not both", file=sys.stderr)
            return 2
        try:
            a.api_key = api_key_from_file(a.api_key_file)
        except ValueError as e:
            print(f"[server] error: {e}", file=sys.stderr)
            return 2
    try:
        shared.api_key = api_key_of(a.api_key)
    except ValueError as e:
        print(f"[server] error: {e}: give a key, or leave --api-key out", file=sys.stderr)
        return 2
    try:
        shared.cors_origins = origins_of(a.cors_origin, "--cors-origin", wildcard=True)
        shared.session_headers = tuple(h.strip().lower() for h in (a.session_headers or "").split(",") if h.strip())
        shared.allowed_hosts = allowed_hosts_of(a.allowed_host)
    except (ValueError, SystemExit) as e:
        fail(str(e).removeprefix("[server] error: "))
    try:                                                # fail fast if the port is taken
        check_listener(a.host, a.port, "--port")
        web_host = check_web_listener(a)
    except OSError:
        fail(f"port {a.port} is in use (--port N)")
    except ValueError as e:
        fail(str(e))
    split = a.web_port is not None
    if shared.allowed_hosts:
        print(tagged("warning", "Host check off, any name is accepted (--allowed-host *)") if "*" in shared.allowed_hosts
              else tagged("hosts", ",".join(shared.allowed_hosts)), flush=True)
    if shared.cors_origins:
        print(tagged("cors", ",".join(shared.cors_origins)), flush=True)
        if "*" in shared.cors_origins and not shared.api_key:
            print(tagged("warning", "any web page can use the model (--api-key KEY)"), flush=True)
    if image_sources.url_hosts or image_sources.dirs or image_sources.remote_only:
        print(tagged("images", f"from other machines{' and this one' if image_sources.remote_only else ''}: "
                               f"url-hosts={','.join(a.image_url_host) or '-'} "
                               f"dirs={','.join(image_sources.dirs) or '-'}"), flush=True)
    registry = Registry([(m.alias or (Path(m.model).name if m.model else "xolotl"),
                          Path(m.model).name if m.model else "xolotl",
                          configured_max_context(cli_engine, file_engine))
                         for m, _, file_engine, cli_engine in settings])
    router = Router([], shared=shared, registry=registry, max_loaded=a.max_loaded_models, max_queue=a.max_queue,
                    queue_timeout=a.queue_timeout, pool_spread=a.pool_spread)
    httpd = serve(router, host=a.host, port=a.port, web_host=web_host, web_port=a.web_port)
    page_host, page_port = (web_host, a.web_port) if split else (a.host, a.port)
    here, page = url_host(a.host), f"http://{url_host(page_host)}:{page_port}/"
    # the one place the addresses and the APIs are printed: the server listens before the models are checked
    print(tagged("ready", f"http://{here}:{a.port}/v1  openai+anthropic  stats {page}"
                 + (" api-key=on" if shared.api_key else "")), flush=True)
    # reachable from other devices: print the addresses
    listeners = [(a.host, a.port, "/v1")] + ([(web_host, a.web_port, "/")] if split else [])
    for host, port, path in [x for x in listeners if x[0] not in LOOPBACK_NAMES]:
        ips = lan_addresses()
        for ip in ips:
            print(tagged("network", f"http://{url_host(ip)}:{port}{path}"), flush=True)
        if not ips:
            print(tagged("network", f"port={port}"), flush=True)
    if any(exposed_without_key(host, shared.api_key) for host, _, _ in listeners):
        print(tagged("warning", "no api key, open to the network (--api-key KEY)"), flush=True)

    def announcer(s: Service, m):
        first_load, said_video = [True], [False]

        def announce():
            """After every weights load: the slot table once, then the weights line (no URL)."""
            engine = s.engine
            if first_load[0]:
                first_load[0] = False
                if not a.mock_engine:
                    warn_tight_ram(engine.info.get("arena_mib"))
                if getattr(engine, "batch", 0):
                    requested = None if m.max_running_cards else m.max_running
                    print(tagged("slots", slots_text(engine.batch, engine.max_context, m.kv_pool, requested) + ", others queue"),
                          flush=True)
            print(tagged("weights", f"loaded{f' {s.model}' if multi else ''}, ctx={engine.max_context} "
                                    f"images={'on' if s.vision else 'off'}"), flush=True)
            # with image input on, whether video works too: the encoder's own word (FFmpeg found or not), once
            video = s.vision.video_state() if s.vision is not None and hasattr(s.vision, "video_state") else None
            if video and not said_video[0]:
                said_video[0] = True
                state, _, why = video.partition(" ")
                print(tagged("video", f"{state}, {why}" if s.dialect.video_pad else "off, this model reads no video"),
                      flush=True)
        return announce

    stopped = threading.Event()

    def register() -> None:
        """Check each model with the engine and put its Service on the router, in the config's order. A model that fails
        is named and left out; the others serve."""
        refused = (lambda path, group: flag_refused(engine_bin, path, group)) if engine_bin else None
        try:
            checked = model_settings(ap, sys.argv[1:], refused)
        except ValueError as e:
            return give_up(f"--config: {e}")
        try:
            known = engine_flags_of(engine_bin) if engine_bin else None
        except ValueError as e:
            return give_up(str(e))
        plans = parallel_map(lambda m: plan_of(m[0], m[2], m[3]), checked)
        cfgs: list[dict | None] = []
        for i, ((m, used, file_engine, cli_engine), plan) in enumerate(zip(checked, plans)):
            try:
                cfgs.append(check_model(m, file_engine, cli_engine, used, known, plan))
            except ModelError as e:
                cfgs.append(None)
                refuse(i, str(e))
        ok = [i for i, c in enumerate(cfgs) if c is not None]
        if not ok:
            return no_models()
        width = max(len(cfgs[i].get("model_name") or "") for i in ok) + 1
        shared_items = [x for x in cfgs[ok[0]].get("items", []) if all(x in cfgs[i].get("items", []) for i in ok[1:])] \
            if len(ok) > 1 else []
        line, shared_sleep = shared_line(shared_items, [checked[i][0].idle_sleep for i in ok])
        if line:
            print(tagged("engine", line), flush=True)
        from serve.totals import totals_path_of, totals_path_for_model, totals_reset_file
        pricing_cli = getattr(a, "pricing_cli", set())
        totals_owner: dict[str, str] = {}
        for i in ok:
            if stopped.is_set():
                return
            m = checked[i][0]
            cfgs[i]["shared_items"], cfgs[i]["name_width"] = shared_items, width
            try:
                configs = replica_configs(cfgs[i])
                replicas = [build_model(m, cfg, logs, multi or len(configs) > 1, known) for cfg in configs]
                s = replicas[0]
                pool = replicas if len(replicas) > 1 else []
                check_models([*router.services, s], {**router.pools, s: replicas})
                for replica in replicas[1:]:
                    replica.share_model_state(s)
                tp = totals_path_of(a.totals_file, a.config)
                if tp and multi:
                    tp = totals_path_for_model(tp, s.model)
                    if tp in totals_owner:
                        raise ModelError(f"models {totals_owner[tp]!r} and {s.model!r} would share the totals file {tp}; "
                                         "rename one of them")
                    totals_owner[tp] = s.model
            except ModelError as e:
                refuse(i, str(e))
                continue
            s.cost_input_per_million = a.cost_in
            s.cost_output_per_million = a.cost_out
            s.cost_cache_write_per_million = a.cost_cache_write
            s.cost_cache_hit_per_million = a.cost_cache_hit
            if tp:
                if a.totals_reset:
                    prev = totals_reset_file(tp)
                    if prev:
                        print(tagged("totals", f"reset {s.model}, previous saved to {prev}"), flush=True)
                s.totals_path = tp
                s.load_totals(pricing_cli)
            for replica in replicas:
                replica.start_idle_unload(unloader=lambda idle_for=None, r=replica: router.unload(r, idle_for=idle_for))
                replica.start_idle_sleep(announce=not shared_sleep, name=s.model if multi else None)
                replica.on_loaded = announcer(replica, m)
            router.add_service(s, i, pool)
        services = list(router.services)
        if not services:
            return no_models()
        refusal = co_resident_refusal(a.max_loaded_models, {s.model: router.cards(s) for s in services})
        if refusal:
            return give_up(refusal)
        if a.max_loaded_models > 1:
            print(tagged("models", f"up to {a.max_loaded_models} loaded at once, one per card; the least recently used "
                                   f"idle one makes room"), flush=True)
        try:
            if a.model_cache_mib and len(services) > 1:
                router.set_cache(*model_cache_plan(a, services))
        except SystemExit:                              # fail() printed why
            return give_up(None)
        router.start_telemetry()
        if router.cache is not None:
            router.start_guard()
        registry.finish()
        first = registry.slots[0].svc
        if a.mock_engine:
            for s in services:
                s.on_loaded()
        if not a.mock_engine and not a.lazy and first is not None:
            if multi or first in router.pools:
                router.preload(first)                   # the first entry; a failed load leaves the others servable
            else:
                first.start_load()                      # the page and the API are up; requests wait for the load
        if a.open:
            open_when_ready(router.front, page, now=bool(a.mock_engine or a.lazy))

    def refuse(index: int, why: str) -> None:
        name = registry.slots[index].name
        print(f"[server] error: model '{name}': {why}", file=sys.stderr, flush=True)
        registry.failed(index, why)

    def no_models() -> None:
        reasons = " | ".join(slot.error for slot in registry.slots if slot.error)
        give_up(f"no model passed its checks: {reasons}")

    def give_up(why) -> None:
        if why:
            print(f"[server] error: {why}", file=sys.stderr, flush=True)
        registry.abort(why or "start failed")

    def register_guarded() -> None:
        try:
            register()
        except Exception:
            import traceback
            traceback.print_exc()
            give_up("the model checks crashed")

    threading.Thread(target=register_guarded, daemon=True, name="register").start()
    # SIGTERM takes Ctrl+C's path (QUIT to the engine) so a container stop does not orphan it
    def on_sigterm(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)   # one stop: a later TERM must not cut the engine's QUIT short
        raise KeyboardInterrupt
    try:
        signal.signal(signal.SIGTERM, on_sigterm)
        # a shell that starts the server in the background leaves SIGINT ignored, and Python then raises no
        # KeyboardInterrupt for it: Ctrl+C's path is installed whatever the server inherited
        signal.signal(signal.SIGINT, signal.default_int_handler)
    except (ValueError, OSError, AttributeError):         # not the main thread
        pass
    rc = 0
    try:
        while True:
            time.sleep(1)                               # a timed wait keeps Ctrl+C deliverable
            first = registry.slots[0].svc
            if registry.fatal is not None:              # the checks of the whole start failed
                rc = 2
                raise KeyboardInterrupt
            if first is not None and first.boot_error is not None:   # the start-up load failed: requests waiting on it get the error
                time.sleep(2)
                rc = 1
                raise KeyboardInterrupt
    except KeyboardInterrupt:
        stopped.set()
        if not rc:
            print("[server] stopping (Ctrl+C again to force)", flush=True)
        services = list(router.services)
        closers = [router.stop, httpd.shutdown]
        for s in router.engines:
            closers += [getattr(s.engine, "close", None), s.vision.close if s.vision else None]
        for close in filter(None, closers):
            try:
                close()
            except KeyboardInterrupt:                   # second Ctrl+C: do not wait for the engine
                for s in router.engines:
                    if getattr(s.engine, "proc", None):
                        s.engine.proc.kill()
            except Exception as exc:                    # an engine that would not end (EngineStuck): the rest still close
                print(f"[server] warning: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        # no engine outlives a server that says it stopped: whatever one an engine object no longer holds ends here
        if lifeline.reap():
            print("[server] an engine was still running and was ended", file=sys.stderr, flush=True)
        print("[server] stopped", flush=True)
    return rc


if __name__ == "__main__":
    code = main()
    # a thread still busy with a late request must not keep a server that has stopped alive
    exiter = threading.Timer(10.0, os._exit, [code if isinstance(code, int) else 1])
    exiter.daemon = True
    exiter.start()
    sys.exit(code)
