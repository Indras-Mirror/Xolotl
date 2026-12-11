"""serve/images.py - image generation (Qwen-Image-2.1-Turbo) through stable-diffusion.cpp's sd-cli.

POST /v1/images/generations takes OpenAI's request shape (prompt, size, n, response_format b64_json|url) plus Strata's
own fields seed and steps.  Each request runs one `sd-cli` process with the arguments the model's card gives for
stable-diffusion.cpp (8 steps, CFG 1, euler, Turbo's sigmas, --diffusion-fa) and returns the PNG files that process
wrote, unchanged: an image from the API is byte for byte the image plain sd-cli writes with the same arguments.

The GPU is shared with the text engine one job at a time: an image job takes the service's turn (the FIFO every chat
request takes), so no chat turn runs on the GPU meanwhile, and the config's "gpu_policy" says what happens to the
text engine during the job (gpu_turn):
  keep    - it stays loaded and idle (an APU's shared memory, a card with room for both)
  shrink  - an engine started with --vram-elastic gives the image job VRAM from its expert cache and takes it back
            afterwards (POST /v1/vram's mechanism; the conversation stays in the engine)
  unload  - its conversation is saved to a session file, the engine is stopped, and the next start restores it
  auto    - (default) keep when there is room for the image job next to it, else shrink when the engine can,
            else unload
The process per request keeps nothing on the GPU between images: when the job ends, all of its memory is free again.

The config's "images" section (written by setup --images, tools/image/install.py):
  {"exe": "engine-image/sd-cli", "backend": "vulkan", "diffusion_model": "...Q8_0.gguf", "vae": "...",
   "llm": "...Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf", "quant": "Q8_0", "args": ["--diffusion-fa"],
   "gpu_policy": "auto", "reload": "lazy"|"eager", "max_n": 4, "max_side": 2048, "timeout_s": 3600,
   "lib_dirs": [...], "uma": false, "need_mib": null, "out_dir": null, "keep_files": 64,
   "native": false}   (native: Strata's own DiT runner, tools/image/sdcpp_native; CUDA / HIP builds)
"""
from __future__ import annotations

import base64
import contextlib
import math
import os
import random
import re
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

# Qwen-Image-2.1-Turbo's own schedule (model_index.json "sample_sigmas") plus the terminal 0, as Unsloth's card passes
# it to sd-cli; it is an 8-step schedule, so another step count leaves the schedule to sd.cpp
TURBO_SIGMAS = "1.0,0.978453,0.95418,0.926626,0.89508,0.845148,0.704534,0.414568,0.0"
TURBO_STEPS = 8
MODEL_NAME = "qwen-image-2.1-turbo"
POLICIES = ("auto", "keep", "shrink", "unload")
SIZE_STEP = 32                     # sd.cpp's Qwen-Image-2.1 docs: dimensions divisible by 32
MIN_SIDE = 256
FILE_NAME = re.compile(r"^[0-9a-f]{32}\.png\Z")
STEP_LINE = re.compile(r"\|\s*(\d+)/(\d+)\s*-")      # sd.cpp's progress bar: "|====    | 3/8 - 14.1s/it"


class ImageRequestError(ValueError):
    """A request the image endpoint refuses (400)."""


class ImageJobFailed(RuntimeError):
    """sd-cli ended without the images (500); the message carries the end of its log."""


def _cfg_int(cfg: dict, key: str, default: int | None, lo: int, hi: int | None = None) -> int | None:
    v = cfg.get(key)
    if v is None:
        return default
    if isinstance(v, bool) or not isinstance(v, int) or v < lo or (hi is not None and v > hi):
        bound = f"from {lo} to {hi}" if hi is not None else f"{lo} or more"
        raise ValueError(f'images "{key}" must be a whole number ({bound}), not {v!r}')
    return v


def _cfg_pos_float(cfg: dict, key: str, default: float) -> float:
    v = cfg.get(key)
    if v is None:
        return default
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
        raise ValueError(f'images "{key}" must be a positive number, not {v!r}')
    return float(v)


def parse_size(value, max_side: int) -> tuple[int, int]:
    """OpenAI's size, "1024x1024" (or "auto": 1024x1024 capped by max_side) -> (width, height); each side a multiple
    of 32 from 256 to max_side."""
    if value is None or value == "auto":
        side = min(1024, max_side - (max_side % SIZE_STEP))
        if side < MIN_SIDE:
            raise ImageRequestError(f"size: max_side ({max_side}) must be at least {MIN_SIDE}")
        return side, side
    if not isinstance(value, str):
        raise ImageRequestError("size: a string WIDTHxHEIGHT, e.g. \"1024x1024\"")
    m = re.fullmatch(r"\s*([0-9]{2,5})\s*[xX×]\s*([0-9]{2,5})\s*", value)
    if not m:
        raise ImageRequestError(f"size: WIDTHxHEIGHT, e.g. \"1024x1024\", not {value!r}")
    w, h = int(m.group(1)), int(m.group(2))
    for side in (w, h):
        if side < MIN_SIDE or side > max_side or side % SIZE_STEP:
            raise ImageRequestError(f"size {w}x{h}: each side a multiple of {SIZE_STEP} from {MIN_SIDE} to {max_side}")
    return w, h


def _int_field(req: dict, key: str, lo: int, hi: int, default):
    v = req.get(key)
    if v is None:
        return default
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise ImageRequestError(f"{key}: a whole number from {lo} to {hi}")
    return v


def parse_request(req: dict, cfg: dict) -> dict:
    """The fields of one /v1/images/generations request, checked.  Unknown OpenAI fields (quality, style, user,
    background, moderation) are accepted and ignored; an output format other than PNG is refused."""
    prompt = req.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ImageRequestError("prompt: a non-empty string")
    if len(prompt) > 16000:
        raise ImageRequestError("prompt: at most 16000 characters")
    if "\0" in prompt:
        raise ImageRequestError("prompt: no NUL characters")
    fmt = req.get("response_format")
    if fmt is None:
        fmt = "b64_json"
    if fmt not in ("b64_json", "url"):
        raise ImageRequestError("response_format: b64_json or url")
    out_fmt = req.get("output_format")
    if out_fmt not in (None, "png"):
        raise ImageRequestError("output_format: only png")
    max_side = 2048 if cfg.get("max_side") is None else int(cfg["max_side"])
    w, h = parse_size(req.get("size"), max_side)
    max_n = 4 if cfg.get("max_n") is None else int(cfg["max_n"])
    n = _int_field(req, "n", 1, max_n, 1)
    default_steps = TURBO_STEPS if cfg.get("steps") is None else int(cfg["steps"])
    steps = _int_field(req, "steps", 1, 100, default_steps)
    seed = _int_field(req, "seed", 0, 2**62, None)
    if seed is None:
        seed = random.SystemRandom().randrange(0, 2**31)
    return {"prompt": prompt, "width": w, "height": h, "n": n, "steps": steps, "seed": seed, "response_format": fmt}


def sd_cli_args(cfg: dict, job: dict, out_pattern: str) -> list[str]:
    """The sd-cli command for one job: the model card's stable-diffusion.cpp command (8 steps, CFG 1, euler, Turbo's
    sigmas, --diffusion-fa from the config's args), the size, seed and batch count, and the config's other args."""
    cmd = [str(cfg["exe"]),
           "--diffusion-model", str(cfg["diffusion_model"]), "--vae", str(cfg["vae"]), "--llm", str(cfg["llm"]),
           "-p", job["prompt"],
           "--steps", str(job["steps"]), "--cfg-scale", "1.0", "--sampling-method", "euler",
           "-W", str(job["width"]), "-H", str(job["height"])]
    if job["steps"] == TURBO_STEPS:
        cmd += ["--sigmas", str(cfg.get("sigmas") or TURBO_SIGMAS)]
    cmd += ["-s", str(job["seed"])]
    if job["n"] > 1:
        cmd += ["-b", str(job["n"])]
    cmd += ["-o", out_pattern]
    cmd += [str(a) for a in (cfg.get("args") or [])]
    if cfg.get("native") is True:                   # Strata's DiT runner inside sd-cli (CUDA / HIP builds)
        cmd += ["--model-args", "qwen_image_2_1_native=1"]
    return cmd


def image_env(cfg: dict, base: dict | None = None) -> dict:
    """sd-cli's environment: the libraries its backend needs (ROCm's, setup's lib_dirs) first on the search path, the
    GPU to use when the config names one, and the config's own "env"."""
    env = dict(os.environ if base is None else base)
    dirs = [str(d) for d in cfg.get("lib_dirs") or [] if Path(d).is_dir()]
    if dirs:
        var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        env[var] = os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
    gpu = cfg.get("gpu")
    if gpu is not None:
        var = {"cuda": "CUDA_VISIBLE_DEVICES", "hip": "HIP_VISIBLE_DEVICES",
               "vulkan": "GGML_VK_VISIBLE_DEVICES"}.get(cfg.get("backend"))
        if var:
            # one card is "1"; a list ([1, 0], "1,0") is every one of them, in order - str() of a list is not a device list
            env[var] = ",".join(str(x).strip() for x in gpu if str(x).strip() != "") if isinstance(gpu, (list, tuple)) else str(gpu)
            if var == "CUDA_VISIBLE_DEVICES":
                env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    for k, v in (cfg.get("env") or {}).items():
        env[str(k)] = str(v)
    return env


def need_mib(cfg: dict, width: int, height: int) -> int:
    """The GPU memory an image job is planned with: the three model files plus the working buffers (about 2 GiB plus
    4 GiB per megapixel at Turbo's settings; the 780M baseline peaked 7.4 GB over the weights at 1024x1024 on HIP);
    the config's "need_mib" overrides it."""
    if cfg.get("need_mib") is not None:
        return int(cfg["need_mib"])
    files = 0
    for k in ("diffusion_model", "vae", "llm"):
        try:
            files += Path(cfg[k]).stat().st_size
        except (OSError, KeyError, TypeError):
            pass
    work = (2 << 30) + int(4 * (1 << 30) * width * height / (1024 * 1024))
    return (files + work) >> 20


class ImageGen:
    """One sd-cli process per request, one request at a time (the service's turn, gpu_turn)."""

    def __init__(self, cfg: dict, log=None):
        self.cfg = dict(cfg)
        policy = "auto" if self.cfg.get("gpu_policy") is None else self.cfg["gpu_policy"]
        if policy not in POLICIES:
            raise ValueError(f'images "gpu_policy" must be one of {", ".join(POLICIES)}, not {policy!r}')
        reload = "lazy" if self.cfg.get("reload") is None else self.cfg["reload"]
        if reload not in ("lazy", "eager"):
            raise ValueError(f'images "reload" must be lazy or eager, not {reload!r}')
        for k in ("exe", "diffusion_model", "vae", "llm"):
            if not isinstance(self.cfg.get(k), str) or not self.cfg[k]:
                raise ValueError(f'the config\'s "images" section needs "{k}" (run setup with --images again)')
        keep_files = _cfg_int(self.cfg, "keep_files", 64, 1)
        _cfg_int(self.cfg, "max_n", 4, 1)
        _cfg_int(self.cfg, "max_side", 2048, MIN_SIDE)
        _cfg_int(self.cfg, "steps", TURBO_STEPS, 1, 100)
        _cfg_pos_float(self.cfg, "timeout_s", 3600.0)
        _cfg_int(self.cfg, "need_mib", None, 1)
        self.policy, self.reload = policy, reload
        self.model = self.cfg.get("model_name") or MODEL_NAME
        self.log = log
        out = self.cfg.get("out_dir")
        self.dir = Path(out) if out else Path(tempfile.mkdtemp(prefix="strata-images-"))
        self.dir.mkdir(parents=True, exist_ok=True)
        self.keep_files = keep_files
        self.lock = threading.Lock()              # one sd-cli at a time even when the service's turn is not taken
        self._store_lock = threading.Lock()
        self._store_seq = 0
        self._store_order: dict[str, int] = {}
        self.totals = {"images": 0, "jobs": 0, "seconds": 0.0, "failed": 0}
        self.last = None                           # the last job's figures (/v1/status)
        self.progress = None                       # (step, steps) of the running job

    def missing(self) -> list[str]:
        return [self.cfg[k] for k in ("exe", "diffusion_model", "vae", "llm") if not Path(self.cfg[k]).exists()]

    def _say(self, text: str) -> None:
        print(f"[strata] {text}", flush=True)
        if self.log is not None:
            try:
                self.log.write(f"[images] {text}\n")
                self.log.flush()
            except (OSError, ValueError):
                pass

    def _prune(self, keep: str | None = None) -> None:
        """Keep the newest keep_files PNGs of response_format url (the oldest go)."""
        entries = []
        for p in self.dir.glob("*.png"):
            if not FILE_NAME.fullmatch(p.name):
                continue
            try:
                mtime = p.stat().st_mtime_ns
            except OSError:
                continue
            entries.append((p.name == keep, mtime, self._store_order.get(p.name, 0), p))
        entries.sort(key=lambda item: (item[0], item[1], item[2]))
        for _, _, _, p in entries[:max(0, len(entries) - self.keep_files)]:
            self._store_order.pop(p.name, None)
            with contextlib.suppress(OSError):
                p.unlink()

    def file(self, name: str) -> Path | None:
        """A stored image (response_format url) by its name, or None."""
        if not FILE_NAME.fullmatch(name or ""):
            return None
        p = self.dir / name
        return p if p.is_file() else None

    def run(self, job: dict, cancel: threading.Event | None = None) -> tuple[list[bytes], dict]:
        """Run sd-cli for `job` (parse_request's dict) -> (the PNG files' bytes in order, figures).  The caller holds
        the GPU turn.  ImageJobFailed when sd-cli fails, times out or is cancelled."""
        work = Path(tempfile.mkdtemp(prefix="job-", dir=self.dir))
        pattern = str(work / "img_%d.png")
        cmd = sd_cli_args(self.cfg, job, pattern)
        timeout = _cfg_pos_float(self.cfg, "timeout_s", 3600.0)
        logf = work / "sd-cli.log"
        try:
            with self.lock:
                t0 = time.monotonic()
                if cancel is not None and cancel.is_set():
                    self.totals["failed"] += 1
                    what = "cancelled (the client left)"
                    self._say(f"image job failed: {what}")
                    raise ImageJobFailed(what)
                self.progress = (0, job["steps"])
                try:
                    why = None
                    with open(logf, "w", encoding="utf-8", errors="replace") as lf:
                        try:
                            from serve import lifeline
                            proc = lifeline.popen(cmd, "image", stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                                  stdin=subprocess.DEVNULL, env=image_env(self.cfg),
                                                  cwd=str(work), text=True, errors="replace", bufsize=1)
                        except OSError as e:
                            self.totals["failed"] += 1
                            self._say(f"image job failed: sd-cli did not start ({cmd[0]}): {e}")
                            raise ImageJobFailed(f"sd-cli did not start ({cmd[0]}): {e}") from e

                        def pump():
                            try:
                                for line in proc.stdout:
                                    with contextlib.suppress(OSError, ValueError):
                                        lf.write(line)
                                    m = STEP_LINE.search(line)
                                    if m:
                                        self.progress = (int(m.group(1)), int(m.group(2)))
                            except (OSError, ValueError):
                                pass

                        reader = threading.Thread(target=pump, daemon=True)
                        reader.start()
                        try:
                            while proc.poll() is None:
                                if cancel is not None and cancel.is_set():
                                    why = "cancelled (the client left)"
                                elif time.monotonic() - t0 > timeout:
                                    why = f"it ran past timeout_s ({timeout:g} s)"
                                if why:
                                    with contextlib.suppress(OSError):
                                        proc.kill()
                                    break
                                _wait_brief(cancel, 0.2)
                            with contextlib.suppress(subprocess.TimeoutExpired):
                                proc.wait(timeout=30)
                            if proc.poll() is not None:
                                lifeline.release(proc)
                            reader.join(timeout=10)
                        finally:
                            if proc.poll() is None:
                                with contextlib.suppress(OSError):
                                    proc.kill()
                            if proc.stdout is not None:
                                with contextlib.suppress(OSError):
                                    proc.stdout.close()
                            if reader.is_alive():
                                reader.join(timeout=1)
                    secs = time.monotonic() - t0
                    log = logf.read_text(encoding="utf-8", errors="replace")
                    outs = [work / f"img_{i}.png" for i in range(job["n"])]
                    if why or proc.returncode != 0 or not all(p.is_file() for p in outs):
                        self.totals["failed"] += 1
                        tail = "\n".join(log.strip().splitlines()[-12:])
                        what = why or (f"sd-cli exited with code {proc.returncode}" if proc.returncode
                                       else "sd-cli wrote no image")
                        self._say(f"image job failed: {what}\n{tail}")
                        raise ImageJobFailed(f"{what}; the end of its log:\n{tail}")
                    images = [p.read_bytes() for p in outs]
                    figures = {"seconds": round(secs, 2), "steps": job["steps"], "n": job["n"],
                               "size": f"{job['width']}x{job['height']}", "seed": job["seed"],
                               "backend": self.cfg.get("backend"), "quant": self.cfg.get("quant")}
                    for key, pat in (("text_encode_ms", r"get_learned_condition completed, taking ([0-9.]+) ?ms"),
                                     ("sampling_s", r"sampling completed, taking ([0-9.]+) ?s"),
                                     ("vae_decode_s", r"decode_first_stage completed, taking ([0-9.]+) ?s")):
                        m = re.findall(pat, log)
                        if m:
                            figures[key] = float(m[-1])
                    self.totals["jobs"] += 1
                    self.totals["images"] += job["n"]
                    self.totals["seconds"] += secs
                    self.last = figures
                    return images, figures
                finally:
                    self.progress = None
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def store(self, data: bytes) -> str:
        """Keep one PNG for response_format url -> its file name (32 random hex digits: the name is the access)."""
        name = secrets.token_hex(16) + ".png"
        tmp = self.dir / f".{name}.tmp"
        with self._store_lock:
            try:
                tmp.write_bytes(data)
                os.replace(tmp, self.dir / name)
            finally:
                with contextlib.suppress(OSError):
                    tmp.unlink()
            self._store_seq += 1
            self._store_order[name] = self._store_seq
            self._prune(keep=name)
        return name

    def response(self, images: list[bytes], job: dict, figures: dict, base_url: str) -> dict:
        data = []
        for i, png in enumerate(images):
            item = {"revised_prompt": job["prompt"], "seed": job["seed"] + i}
            if job["response_format"] == "url":
                item["url"] = f"{base_url}/v1/images/files/{self.store(png)}"
            else:
                item["b64_json"] = base64.b64encode(png).decode("ascii")
            data.append(item)
        return {"created": int(time.time()), "data": data, "model": self.model,
                "output_format": "png", "size": f"{job['width']}x{job['height']}", "strata": figures}

    def status(self) -> dict:
        out = {"enabled": True, "model": self.model, "backend": self.cfg.get("backend"),
               "quant": self.cfg.get("quant"), "gpu_policy": self.policy, **dict(self.totals)}
        progress = self.progress
        if progress:
            out["step"], out["steps"] = progress
        last = self.last
        if last:
            out["last"] = last
        return out


# ------------------------------------------------------------------------------------------- the GPU turn
def resolve_policy(svc, gen: ImageGen, need: int) -> str:
    """auto -> keep / shrink / unload for this job (see the module's docstring); a fixed policy is kept, except that
    an engine that is not running (or is already asleep) has nothing to give back (keep)."""
    eng = svc.engine
    running = not hasattr(eng, "alive") or eng.alive()
    asleep = svc._asleep() if hasattr(svc, "_asleep") else bool(getattr(eng, "sleeping", False))
    if not running or asleep or not hasattr(eng, "unload"):
        return "keep"
    if gen.policy != "auto":
        return gen.policy
    if gen.cfg.get("uma"):
        return "keep"                         # an APU: the image job and the engine share the RAM either way
    free = svc.free_vram_mib()
    if free is None or free >= need:
        return "keep"
    if engine_elastic(eng):
        return "shrink"
    return "unload"


def engine_elastic(eng) -> bool:
    """An engine that resizes its expert cache on request (--vram-elastic, #533)."""
    if not hasattr(eng, "vram"):
        return False
    if (getattr(eng, "info", None) or {}).get("vram_elastic"):
        return True
    spawn = getattr(eng, "spawn", None)
    args = spawn[1] if isinstance(spawn, (list, tuple)) and len(spawn) > 1 else []
    return "--vram-elastic" in (args or [])


def _client_gone(svc) -> Exception:
    """The server module's ClientGone (it may run as __main__, so not imported by name)."""
    import sys
    return getattr(sys.modules.get(type(svc).__module__), "ClientGone", RuntimeError)()


def _parallel_busy(svc, eng) -> bool:
    with svc.status_lock:
        if getattr(svc, "live_reqs", None):
            return True
    return any(getattr(eng, "slot_busy", ()) or ())


def _wait_brief(cancel: threading.Event | None, seconds: float = 0.05) -> None:
    if cancel is not None:
        cancel.wait(seconds)
    else:
        time.sleep(seconds)


def _acquire_lock(lock, cancel: threading.Event | None) -> bool:
    if cancel is None:
        lock.acquire()
        return True
    while not lock.acquire(timeout=0.25):
        if cancel.is_set():
            return False
    return True


def _set_restore_after_load(svc, path: str) -> None:
    prev = getattr(svc, "restore_after_load", None)
    if prev and prev != path:
        with contextlib.suppress(OSError):
            os.unlink(prev)
    svc.restore_after_load = path


def _shrink_restore_reserve(svc):
    if getattr(svc, "vision_held", False) and getattr(svc, "vision", None) is not None:
        return (svc.vram_reserve or 0) + getattr(svc.vision, "elastic_mib", 0)
    return svc.vram_reserve


@contextlib.contextmanager
def gpu_turn(svc, gen: ImageGen, job: dict, cancel: threading.Event | None = None):
    """The image job's turn on the GPU: the service's FIFO (and, with parallel requests, the engine's control lines
    once no slot is generating), and the text engine made room for it per the policy.  Yields the policy used."""
    with svc.status_lock:
        svc.status["queued"] += 1
    queued = True
    fifo_held = False
    ctl = None
    try:
        while True:
            if cancel is not None and cancel.is_set():
                raise _client_gone(svc)
            if not _acquire_lock(svc.fifo, cancel):
                raise _client_gone(svc)
            fifo_held = True
            eng = svc.engine
            cand_ctl = getattr(eng, "ctl", None) if getattr(eng, "batch", 0) else None
            if cand_ctl is None:
                break
            if not cand_ctl.acquire(timeout=0.05):
                svc.fifo.release()
                fifo_held = False
                if cancel is not None and cancel.is_set():
                    raise _client_gone(svc)
                _wait_brief(cancel, 0.05)
                continue
            if _parallel_busy(svc, eng):
                cand_ctl.release()
                svc.fifo.release()
                fifo_held = False
                if cancel is not None and cancel.is_set():
                    raise _client_gone(svc)
                _wait_brief(cancel, 0.05)
                continue
            ctl = cand_ctl
            break
        with svc.status_lock:
            svc.status["queued"] -= 1
        queued = False
        need = need_mib(gen.cfg, job["width"], job["height"])
        policy = resolve_policy(svc, gen, need)
        restore = None
        with svc.status_lock:
            svc.status.update(busy=True, phase="generating an image", started=time.time(),
                              first_token=None, prompt_tokens=None, generated=None, max_tokens=None)
        try:
            restore = _make_room(svc, gen, policy, need)
            yield policy
        finally:
            try:
                if restore is not None:
                    _give_back(svc, gen, policy, restore)
            finally:
                with svc.status_lock:
                    svc.status["busy"] = False
                svc.last_request_at = time.time()
    finally:
        if ctl is not None:
            ctl.release()
        if fifo_held:
            svc.fifo.release()
        if queued:
            with svc.status_lock:
                svc.status["queued"] -= 1


def _make_room(svc, gen: ImageGen, policy: str, need: int):
    """Do what `policy` says before the job; -> what _give_back needs."""
    eng = svc.engine
    if policy == "shrink":
        try:
            out = eng.vram(need)
            gen._say(f"image job: the engine's expert cache gave VRAM back ({out.get('vram_free_mib')} MiB free)")
            return "shrunk"
        except Exception as e:                       # noqa: BLE001 - the job still runs, with what is free
            gen._say(f"image job: the engine could not give VRAM back ({e}); the job runs with what is free")
            return None
    if policy == "unload":
        saved = None
        if hasattr(eng, "session_file") and not getattr(eng, "batch", 0):
            path = str(gen.dir / f"llm-session-{secrets.token_hex(6)}.bin")
            try:
                r = eng.session_file("save", path)
                saved = path
                gen._say(f"image job: the conversation ({r.get('tokens')} tokens) saved; unloading the model")
            except Exception as e:                   # noqa: BLE001 - unloading still frees the GPU
                gen._say(f"image job: the conversation could not be saved ({e}); unloading the model")
                with contextlib.suppress(OSError):
                    os.unlink(path)
        try:
            eng.unload()
        except BaseException:
            if saved:
                with contextlib.suppress(OSError):
                    os.unlink(saved)
            raise
        if svc.vision is not None and hasattr(svc.vision, "unload"):
            try:
                svc.vision.unload()
            except BaseException:
                if saved:
                    _set_restore_after_load(svc, saved)
                raise
        if hasattr(svc, "vision_held"):
            svc.vision_held = False
        return saved or "unloaded"
    return None


def _give_back(svc, gen: ImageGen, policy: str, restore) -> None:
    eng = svc.engine
    if restore == "shrunk":
        try:
            eng.vram(_shrink_restore_reserve(svc))   # preserve elastic vision's VRAM on top of the reserve
        except Exception as e:                       # noqa: BLE001
            gen._say(f"image job: the expert cache did not grow back ({e}); POST /v1/vram can retry")
    elif policy == "unload" and restore:
        if restore != "unloaded":
            _set_restore_after_load(svc, restore)    # Service.ensure_loaded restores it after the next start
        if gen.reload == "eager":
            try:
                svc.ensure_loaded()                  # the caller still holds the FIFO
            except Exception as e:                   # noqa: BLE001 - the next request tries again
                gen._say(f"image job: the model did not load again yet ({e}); the next request loads it")


def restore_session(svc) -> None:
    """After an engine start: restore the conversation an image job saved before it unloaded the engine."""
    path = getattr(svc, "restore_after_load", None)
    if not path:
        return
    svc.restore_after_load = None
    try:
        r = svc.engine.session_file("restore", path)
        print(f"[strata] the conversation from before the image job is back ({r.get('tokens')} tokens)", flush=True)
    except Exception as e:                           # noqa: BLE001 - the engine runs, without the old cache
        print(f"[strata] the conversation from before the image job was not restored ({e}); the next request "
              "reads its prompt again", flush=True)
    finally:
        with contextlib.suppress(OSError):
            os.unlink(path)
