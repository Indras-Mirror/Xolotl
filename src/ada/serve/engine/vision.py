"""The image and video encoder process, and the GPU helpers the engine and encoder environments are built from."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
import queue
from pathlib import Path
from typing import NamedTuple

from serve.engine import lifeline
from serve.engine.image_source import AUDIO, VIDEO, ImageSources, load_image
from serve.util.console import tagged

# Reads of the encoder's pipe have a timeout: a read that never returns would hold the request turn for good.
# Generous: a cold model load or a slow encode is not a hang. A silent encoder is killed and the next request
# starts a fresh one.
VISION_READY_S = 300.0
VISION_ENCODE_S = 300.0
VISION_CACHE_BYTES = 1 << 30                    # room for about 64 images
IMAGE_MAX_PIXELS = 64 << 20                     # matches the decoder's kMaxImagePixels
IMAGE_REQUEST_BYTES = 1 << 30                   # one request's images, as the encoder will get them
IMAGE_WAITING_BYTES = 2 << 30                   # all requests' read images waiting for their turn to encode
VIDEO_REQUEST_BYTES = 1 << 30                   # one request's videos, as read
VIDEO_MAX_TOKENS = 8192                         # one video's merged tokens over all its groups (--video-max-tokens)
# what Pillow decodes for a client: formats whose header gives the size that decoding will produce, and whose cost is
# in proportion. Out: EPS (runs Ghostscript), ICO (the size checked is not the size decoded), JPEG 2000 (seconds of
# work that stall the server).
PILLOW_FORMATS = ("JPEG", "PNG", "BMP", "GIF", "WEBP", "TIFF", "AVIF", "HEIF", "TGA", "PPM", "QOI")
_decodes = threading.Semaphore(4)               # reads run outside the request turn: this bounds Pillow's memory


def _unlink_quietly(path: Path) -> None:
    """Drop a scratch file; on Windows the encoder can still hold it open, and a request must not fail for that."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _enc_path(path) -> str:
    """Quote a path the sidecar's ENC or ENCV line would otherwise split: the sidecar reads \\ and \" escapes."""
    text = os.fspath(path)
    if not isinstance(text, str):
        raise TypeError("encoder paths must be text")
    if "\r" in text or "\n" in text or "\0" in text:
        raise ValueError("encoder paths cannot contain CR, LF or NUL")
    if not any(ch.isspace() or ch == '"' for ch in text):
        return text
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def model_plan(engine_bin: str, path: str, value, words: list[str], mode=None, share=None) -> dict:
    """The engine's choice for the gpu, gpu-mode and gpu-share settings (`xolotl --gpu-plan`) for a model with its flags: the
    cards, main first, as "devices" (their CUDA_VISIBLE_DEVICES spelling) and "cards", the "mode" and the "shares", plus the
    lines to print once. The engine parses the flags by the model's own rules first and loads nothing. ValueError with the
    engine's reason."""
    text, mode_text, share_text = gpu_text(value), gpu_text(mode), gpu_text(share)
    cmd = [engine_bin, "--model", path, *words, "--gpu-plan"] + (["--gpu", text] if text else []) + \
        (["--gpu-mode", mode_text] if mode_text else []) + (["--gpu-share", share_text] if share_text else [])
    try:
        run = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
    except (OSError, subprocess.SubprocessError):
        raise ValueError(f"{engine_bin} could not check this model's flags") from None
    errors = [ln.split("error: ", 1)[1].strip() for ln in run.stderr.splitlines() if "error: " in ln]
    try:
        plan = json.loads(run.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        plan = {}
    if plan.get("error"):
        raise ValueError(plan["error"])
    if run.returncode != 0 or not plan:
        raise ValueError("; ".join(errors) or f"{engine_bin} could not check this model's flags (exit code {run.returncode})")
    return plan


def flag_refused(engine_bin: str, path: str, group: list[str]) -> bool:
    """Whether the model refuses the flag. Trailing help exits after parsing the group, before GPU planning."""
    # Keep dry-run mode even if an incomplete group consumes the help argument as its value.
    try:
        run = subprocess.run([engine_bin, "--model", path, "--gpu-plan", *group, "--help"], capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=60)
    except (OSError, subprocess.SubprocessError):
        return False
    return f"unknown argument: {group[0]}" in run.stderr


def _labeled_dir() -> Path | None:
    """A temp directory a Low-integrity process may write, or None if the call is refused: a process started from
    an image labeled Low runs at Low and cannot write the Medium dir this server creates (No-Write-Up), failing
    every embedding write. The DACL is tempfile's own private one (owner, SYSTEM, administrators), inherited here."""
    try:
        import ctypes
        from ctypes import wintypes

        class SecurityAttributes(ctypes.Structure):
            _fields_ = [("nLength", wintypes.DWORD), ("lpSecurityDescriptor", ctypes.c_void_p),
                        ("bInheritHandle", wintypes.BOOL)]

        advapi32, kernel32 = ctypes.windll.advapi32, ctypes.windll.kernel32
        advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = \
            [wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(wintypes.DWORD)]
        kernel32.CreateDirectoryW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(SecurityAttributes)]
        psd = ctypes.c_void_p()
        sddl = "D:P(A;OICI;FA;;;OW)(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)S:(ML;OICI;NW;;;LW)"
        if not advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, 1, ctypes.byref(psd), None):
            return None
        try:
            for _ in range(10):
                directory = Path(tempfile.gettempdir()) / f"xolotl-vision-{uuid.uuid4().hex[:8]}"
                if kernel32.CreateDirectoryW(str(directory),
                                             ctypes.byref(SecurityAttributes(ctypes.sizeof(SecurityAttributes), psd,
                                                                            False))):
                    return directory
        finally:
            kernel32.LocalFree(psd)
    except Exception:
        pass
    return None


def _runs_low(exe) -> bool:
    """Whether the process started from `exe` runs at Low integrity: the only case where the scratch dir this Medium
    server creates is closed to the encoder by No-Write-Up. An unsigned image labeled Low runs at Low; a signed image's
    label is ignored, but the encoder we ship is unsigned. Absent or unreadable: False, the safe side that keeps the
    ordinary private dir rather than opening a Low write to every Low process on the machine."""
    if not exe:
        return False
    try:
        import ctypes
        import re
        from ctypes import wintypes

        advapi32, kernel32 = ctypes.windll.advapi32, ctypes.windll.kernel32
        advapi32.GetNamedSecurityInfoW.restype = wintypes.DWORD
        advapi32.GetNamedSecurityInfoW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                                   ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                                   ctypes.POINTER(ctypes.c_void_p)]
        advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW.restype = wintypes.BOOL
        advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW.argtypes = \
            [ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p),
             ctypes.POINTER(wintypes.DWORD)]
        psd = ctypes.c_void_p()
        if advapi32.GetNamedSecurityInfoW(str(exe), 1, 0x00000010, None, None, None, None, ctypes.byref(psd)) != 0:
            return False
        try:
            text, size = ctypes.c_void_p(), wintypes.DWORD()
            if not advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW(psd, 1, 0x00000010,
                                                                                 ctypes.byref(text), ctypes.byref(size)):
                return False
            try:
                # a Low mandatory label ACE; S-1-16-4096 in case the well-known-SID name is not resolved
                return bool(re.search(r"\(ML;[^)]*;;;(?:LW|S-1-16-4096)\)", ctypes.wstring_at(text.value)))
            finally:
                kernel32.LocalFree(text)
        finally:
            kernel32.LocalFree(psd)
    except Exception:
        return False


def _vision_dir(exe=None) -> Path:
    """The encoder's scratch directory: images in, embeddings out, shared with the encoder process by path. Labeled Low
    only when `exe`, the process that writes it, is a Low image; an ordinary Medium encoder gets tempfile's own private
    dir, so the Low write is not opened to every Low process on the machine."""
    if os.name == "nt" and _runs_low(exe):
        directory = _labeled_dir()
        if directory is not None:
            return directory
    return Path(tempfile.mkdtemp(prefix="xolotl-vision-"))


class VideoRows(NamedTuple):
    """An encoded video: `groups` records of `rows` rows each, and each group's time in seconds. `sound`: the rows of the sound record behind each
    group (0: none behind that one), for a model that hears the video too."""
    groups: int
    rows: int
    times: list
    sound: list | None = None


def video_rows(line: str) -> VideoRows:
    """A video reply's `OK <groups> <nx> <ny> <ms> <time,...> [sound=<rows,...>]` as VideoRows."""
    w = line.split()
    sound = [int(n) for n in w[6][6:].split(",")] if len(w) > 6 and w[6].startswith("sound=") else None
    return VideoRows(int(w[1]), int(w[2]) * int(w[3]), [float(t) for t in w[5].split(",")], sound)


class AudioRows(NamedTuple):
    """An encoded sound clip: its `rows` through the ears (ten a second)."""
    rows: int


def audio_rows(line: str) -> AudioRows:
    """An ENCA reply's `OK <rows> <ms>` as AudioRows."""
    w = line.split()
    return AudioRows(int(w[1]))


VIDEO_CONTAINERS = ("mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpegts,mpeg,mpegvideo,ogg,flv,asf,mxf,dv,nut,rm,wtv,ivf,obu,h264,hevc,m4v,vc1,gif")
AUDIO_CONTAINERS = ("wav,mp3,flac,ogg,opus,aac,mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,amr,ac3,caf,au,aiff,w64")


def sound_of(video: Path, out: Path, most_s: int = 600, containers: str = VIDEO_CONTAINERS, what: str = "video") -> bool:
    """The video's sound at 16 kHz, mono, 32-bit floats, written to `out` by the ffmpeg program. False when it has no sound track, or this
    machine has no ffmpeg program: the video is then read without. Like the picture reader it opens no file or address a video names."""
    program = shutil.which("ffmpeg")
    if program is None:
        print(f"[server] no ffmpeg program found: the {what} is read without its sound", flush=True)
        return False
    run = subprocess.run([program, "-nostdin", "-v", "error", "-y", "-protocol_whitelist", "file", "-format_whitelist", containers,
                          "-i", f"file:{video}", "-map", "0:a:0?", "-t", str(most_s), "-ac", "1", "-ar", "16000", "-f", "f32le", str(out)],
                         stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace", timeout=VISION_ENCODE_S)
    if run.returncode == 0 and out.is_file() and out.stat().st_size >= 4 * 1600:       # a tenth of a second at least
        return True
    _unlink_quietly(out)
    if run.returncode != 0 and "does not contain any stream" not in run.stderr:
        print(f"[server] the {what}'s sound could not be read: {(run.stderr.strip().splitlines() or ['no reason given'])[-1][:200]}", flush=True)
    return False


class MediaManifest(os.PathLike):
    """Engine-owned media handles with a verified-byte fallback for cache eviction or restart."""

    def __init__(self, path: Path, blobs: list[bytes], invalidate):
        self.path, self.blobs = path, blobs
        self.invalidate = invalidate

    def __fspath__(self):
        return os.fspath(self.path)

    def __str__(self):
        return str(self.path)

    def legacy_path(self) -> Path:
        self.invalidate()
        with open(self.path, "wb") as f:
            for blob in self.blobs:
                f.write(blob)
        return self.path


class Vision:
    """The resident `xolotl-vision` encoder: `ENC <image> <out>` and `ENCV <video> <out>` lines in, embeddings out,
    cached by content hash."""

    mode = "cpu"

    def __init__(self, cfg: dict, log=None, env: dict | None = None, start: bool = True, owns_log: bool = False):
        """`start` false: down until the service restarts it, as an unloaded encoder is."""
        args = [cfg["vision_bin"], "--model", cfg["model"]] + (["--gpu"] if cfg.get("gpu") else [])
        self.mode = "gpu" if cfg.get("gpu") else "cpu"
        self._owns_log = owns_log
        if isinstance(log, (str, os.PathLike)):
            log = open(log, "a", encoding="utf-8")
            self._owns_log = True
        self._log = log
        self._init_workdir(cfg["vision_bin"])
        self.spawn = (args, log, env)                   # to start again
        self.stopped = False
        self.ready_s = 0.0                              # last start's time to READY
        self.proc = None
        self.lock = threading.Lock()
        self.cache: dict[str, tuple[Path, int, int, str]] = {}  # LRU cache: file, image tokens, bytes, publish digest
        self.cache_bytes = 0
        cache_mib = cfg.get("cache_mib")
        self.cache_limit_bytes = (max(1, int(cache_mib)) << 20) if cache_mib is not None else None
        self.media_cache = bool(cfg.get("media_cache", False))
        self._verified_blobs: dict[str, bytes] = {}
        self._media_handles: dict[str, str] = {}
        self.pinned: dict[str, int] = {}                # image -> requests using it
        self.videos: dict[str, VideoRows] = {}          # a cached video's groups, beside its cache entry
        self.audios: dict[str, AudioRows] = {}          # a cached sound clip's rows, beside its cache entry
        self.audios: dict[str, AudioRows] = {}          # a cached sound clip's rows, beside its cache entry
        self.raw_keys: dict[str, str] = {}              # raw image sha256 -> normalized cache key
        if start:
            try:
                self._start()
            except BaseException:
                self.close()
                raise
        else:
            self.stopped = True

    def _init_workdir(self, exe) -> None:
        self._workdir_lock = threading.Lock()
        self._workdir_exe = exe
        self._workdir_closed = False
        self.dir = _vision_dir(exe)

    def _ensure_workdir(self) -> Path:
        with self._workdir_lock:
            if self._workdir_closed:
                raise ValueError("the vision encoder has shut down")
            if not self.dir.is_dir():
                self.dir = _vision_dir(self._workdir_exe)   # keep the encoder's Windows integrity label
            return self.dir

    def _close_workdir(self) -> None:
        with self._workdir_lock:
            self._workdir_closed = True
        getattr(self, "_verified_blobs", {}).clear()
        shutil.rmtree(self.dir, ignore_errors=True)

    def _cleanup_proc(self, proc=None) -> None:
        """Kill, reap, and close the pipes of a sidecar child process."""
        proc = self.proc if proc is None else proc
        if proc is None:
            return
        poll = getattr(proc, "poll", None)
        kill = getattr(proc, "kill", None)
        try:
            if callable(kill) and (not callable(poll) or poll() is None):
                kill()
        except OSError:
            pass
        wait = getattr(proc, "wait", None)
        if callable(wait):
            try:
                wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
        for stream in (getattr(proc, "stdin", None), getattr(proc, "stdout", None), getattr(proc, "stderr", None)):
            if stream is not None and hasattr(stream, "close"):
                try:
                    stream.close()
                except (OSError, ValueError):
                    pass
        if self.proc is proc:
            self.proc = None

    def _start(self):
        from serve.engine.process import frame_pipes  # keep the server dependencies out of config parsing

        args, log, env = self.spawn
        t0 = time.time()
        proc = lifeline.popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log or subprocess.DEVNULL,
                              text=True, encoding="utf-8", bufsize=1, env=env)
        self.proc = proc
        try:
            frame_pipes(proc, False)
            line = self._readline(VISION_READY_S, "the vision encoder did not start")
            if line.startswith("VIDEO "):                # whether it reads video, before READY
                self.video = line[6:].strip()
                line = self._readline(VISION_READY_S, "the vision encoder did not start")
            if not line.startswith("READY"):
                raise RuntimeError("the vision encoder did not start: " + line.strip())
        except BaseException:
            self.stopped = True
            self._cleanup_proc(proc)
            raise
        self.ready_s = time.time() - t0
        self.stopped = False

    def _readline(self, timeout: float, what: str) -> str:
        """One line from the encoder, waiting at most `timeout` s. On a timeout the encoder is killed, so the next
        request starts a fresh one, and the read raises RuntimeError instead of holding the request turn."""
        proc = self.proc
        got: queue.Queue = queue.Queue()

        def read():
            try:
                got.put(proc.stdout.readline())
            except (OSError, ValueError):               # killed under the read
                got.put("")

        threading.Thread(target=read, daemon=True).start()
        try:
            return got.get(timeout=timeout)
        except queue.Empty:
            try:
                proc.kill()
            except OSError:
                pass
            raise RuntimeError(f"{what}: it said nothing for {timeout:.0f} s") from None

    video = None                                        # "on <release> ..." or "off <reason>", from the encoder

    def alive(self) -> bool:
        return not self.stopped and self.proc is not None and self.proc.poll() is None

    def video_state(self):
        """Whether the encoder reads video ("on ..." / "off <reason>"); None before it has said."""
        return self.video

    def read_video(self, source, allowed: ImageSources | None = None) -> bytes:
        """A video's bytes, read under the request's policy (VIDEO_MAX_BYTES at most). Decoding is the encoder's."""
        return load_image(source, allowed, VIDEO)

    def read_audio(self, source, allowed: ImageSources | None = None) -> bytes:
        """A sound clip's bytes, read under the request's policy (AUDIO_MAX_BYTES at most). Decoded by the ffmpeg program."""
        return load_image(source, allowed, AUDIO)

    def unload(self):
        """Stop the encoder; encoded images stay cached on disk."""
        self._quit()
        self.stopped = True

    def restart(self):
        """Start the encoder again, keeping the cache."""
        self._cleanup_proc()
        self._start()

    def read(self, sources: list, allowed: ImageSources | None = None) -> list[bytes]:
        """The request's images, read under its policy and normalized, each source once. Called outside the request
        turn, so a slow source holds up only its own request."""
        seen: dict[str, bytes] = {}
        out, total = [], 0
        lock = getattr(self, "lock", None)
        raw_keys = getattr(self, "raw_keys", None)
        cache = getattr(self, "cache", None)
        for source in sources:
            if not isinstance(source, str) or source not in seen:
                raw = load_image(source, allowed)
                hit = False
                rkey = None
                if lock is not None and raw_keys is not None and cache is not None:
                    rkey = hashlib.sha256(raw).hexdigest()[:32]
                    with lock:
                        nkey = raw_keys.get(rkey)
                        hit = nkey is not None and nkey in cache
                if hit:
                    data = raw
                else:
                    data = self.normalize(raw)
                    if data is not raw and rkey is not None and lock is not None and raw_keys is not None:
                        nkey = hashlib.sha256(data).hexdigest()[:32]
                        with lock:
                            raw_keys[rkey] = nkey
                            if len(raw_keys) > 256:
                                raw_keys.pop(next(iter(raw_keys)))
                total += len(data)
                if total > IMAGE_REQUEST_BYTES:
                    raise ValueError(f"the request's images are larger than {IMAGE_REQUEST_BYTES >> 20} MiB")
                seen[source] = data
            out.append(seen[source])
        return out

    @staticmethod
    def _exif_rotated(data: bytes) -> bool:
        """A JPEG whose EXIF Orientation says it is stored turned (phones do this for portrait photos): the decoder
        ignores the tag. False without Pillow, or when the tag is missing, 1 or unreadable."""
        try:
            import io
            from PIL import Image
            with Image.open(io.BytesIO(data), formats=["JPEG"]) as im:
                return im.getexif().get(0x0112, 1) not in (None, 0, 1)
        except Exception:  # noqa: BLE001 - any failure leaves the image as it was sent
            return False

    @staticmethod
    def normalize(data: bytes) -> bytes:
        """Formats the decoder reads pass through; others are converted to PNG. A JPEG with an EXIF Orientation
        other than 1 is turned upright first (needs Pillow). An image past IMAGE_MAX_PIXELS is refused before its
        pixels are loaded; the decoder enforces the same budget for the formats it reads itself."""
        jpeg = data[:3] == b"\xff\xd8\xff"
        if (jpeg and not Vision._exif_rotated(data)) or data[:8] == b"\x89PNG\r\n\x1a\n" or data[:2] == b"BM" or \
                data[:6] in (b"GIF87a", b"GIF89a"):
            return data
        with _decodes:
            return Vision._converted(data)

    @staticmethod
    def _converted(data: bytes) -> bytes:
        """The image through Pillow, as a PNG."""
        try:
            import io
            from PIL import Image, UnidentifiedImageError
        except ImportError:
            raise ValueError("this image format needs Pillow (`uv sync` in the Xolotl folder); JPEG, PNG, BMP and "
                             "GIF work without it") from None
        try:
            Image.init()                                 # plugin sets differ between builds
            im = Image.open(io.BytesIO(data), formats=[f for f in PILLOW_FORMATS if f in Image.OPEN])
            width, height = im.size
            if width * height > IMAGE_MAX_PIXELS:
                raise ValueError(f"the image is {width}x{height} pixels; the limit is "
                                 f"{IMAGE_MAX_PIXELS >> 20} megapixels")
            im.load()
            from PIL import ImageOps
            im = ImageOps.exif_transpose(im)             # the camera's orientation tag, applied
        except ValueError:
            raise                                        # the pixel budget's own message
        except Image.DecompressionBombError:
            raise ValueError(f"the image is larger than {IMAGE_MAX_PIXELS >> 20} megapixels") from None
        except UnidentifiedImageError:
            raise ValueError("the image could not be read: not a format this server decodes") from None
        except Exception as e:
            raise ValueError(f"the image could not be read ({e})") from None
        if im.mode in ("RGBA", "LA", "P") and "transparency" in im.info or im.mode in ("RGBA", "LA"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))   # transparency becomes white
            bg.paste(im, mask=im.split()[-1])
            im = bg
        elif im.mode != "RGB":
            im = im.convert("RGB")
        out = io.BytesIO()
        im.save(out, format="PNG", compress_level=1)
        return out.getvalue()

    def encode(self, images: list[bytes]) -> tuple[Path, list[int]]:
        """Encode a request's images (from read) into one embeddings file; return it and each image's token count."""
        pins = []
        try:
            encoded = self._encode_pinned(images, pins)
            return self._combine(encoded), [n for _, n in encoded]
        finally:
            with self.lock:
                for k in pins:
                    self.pinned[k] -= 1
                    if not self.pinned[k]:
                        del self.pinned[k]
                self._evict()

    def encode_media(self, jobs: list) -> tuple[Path, list]:
        """Encode a request's images, videos and sound clips, (kind, bytes, video options) in prompt order, into one embeddings
        file; return it and per item an image's token count, a video's VideoRows or a sound clip's AudioRows."""
        pins = []
        try:
            images = self._encode_pinned([data for kind, data, _ in jobs if kind == "image"], pins)
            parts, k = [], 0
            for kind, data, opts in jobs:
                if kind == "image":
                    parts.append(images[k])             # (verified bytes, token count)
                    k += 1
                elif kind == "audio":
                    parts.append(self._encode_audio(data, pins))                # (verified bytes, AudioRows)
                else:
                    parts.append(self._encode_video(data, opts or {}, pins))   # (verified bytes, VideoRows)
            return self._combine(parts), [r for _, r in parts]
        finally:
            with self.lock:
                for k in pins:
                    self.pinned[k] -= 1
                    if not self.pinned[k]:
                        del self.pinned[k]
                self._evict()

    def _combine(self, parts):
        blobs = [blob for blob, _ in parts]
        handles = []
        if getattr(self, "media_cache", False) and getattr(self, "in_engine", False):
            with self.lock:
                by_blob = {id(blob): self._media_handles.get(k) for k, blob in self._verified_blobs.items()}
                handles = [by_blob.get(id(blob)) for blob in blobs]
        combined = self._ensure_workdir() / f"req-{uuid.uuid4().hex[:12]}.sve"
        try:
            with open(combined, "wb") as f:
                if handles and all(handles):
                    f.write(("SVM1\n" + "\n".join(handles) + "\n").encode("ascii"))
                else:
                    for blob in blobs:
                        f.write(blob)
        except BaseException:
            _unlink_quietly(combined)
            raise
        if handles and all(handles):
            def invalidate():
                # Other in-flight requests may still own manifests; each can retry independently.
                with self.lock:
                    stale = set(handles)
                    for key, handle in list(self._media_handles.items()):
                        if handle in stale:
                            del self._media_handles[key]
            return MediaManifest(combined, blobs, invalidate)
        return combined

    def _encode_video(self, data: bytes, opts: dict, pins: list[str]) -> tuple[bytes, VideoRows]:
        """One video through ENCV, cached by its bytes and the sampling asked for."""
        words = " ".join(f"{k}={opts[k]!r}" if isinstance(opts[k], float) else f"{k}={opts[k]}" for k in sorted(opts))
        key = hashlib.sha256(data + b"\0" + words.encode()).hexdigest()[:32]
        with self.lock:
            self._pin(key, pins)
            blob = self._read_verified(key)
            if blob is not None and key in self.videos:
                return blob, self.videos[key]
            tag = uuid.uuid4().hex[:8]                                 # per attempt, as for an image
            directory = self._ensure_workdir()
            vid, part, out = directory / f"{key}-{tag}.vid", directory / f"{key}-{tag}.part", directory / f"{key}.sve"
            vid.write_bytes(data)
            sound = Path(f"{vid}.f32")                                 # where the engine looks for it (ENCV sound=1)
            try:
                heard = getattr(self, "hears_video", False) and sound_of(vid, sound)
                line = self._encv(vid, part, f"{words} sound=1".strip() if heard else words)
            finally:
                _unlink_quietly(vid)
                _unlink_quietly(sound)
            if not line.startswith("OK"):
                _unlink_quietly(part)
                raise ValueError("the video could not be read: " + (line[4:] if line.startswith("ERR") else
                                                                     "the vision encoder stopped"))
            os.replace(part, out)                                      # published whole
            rows = video_rows(line)
            self.videos[key] = rows
            blob, _ = self._remember(key, out, rows.groups * rows.rows + sum(rows.sound or ()))
            return blob, rows

    def _encode_audio(self, data: bytes, pins: list[str]) -> tuple[bytes, AudioRows]:
        """One sound clip through ENCA, cached by its bytes."""
        key = hashlib.sha256(data + b"\0audio").hexdigest()[:32]
        with self.lock:
            self._pin(key, pins)
            blob = self._read_verified(key)
            if blob is not None and key in self.audios:
                return blob, self.audios[key]
            tag = uuid.uuid4().hex[:8]
            directory = self._ensure_workdir()
            src, part, out = directory / f"{key}-{tag}.aud", directory / f"{key}-{tag}.part", directory / f"{key}.sve"
            src.write_bytes(data)
            sound = Path(f"{src}.f32")
            try:
                if not sound_of(src, sound, containers=AUDIO_CONTAINERS, what="sound clip"):
                    raise ValueError("the sound could not be read")
                line = self._enca(sound, part)
            finally:
                _unlink_quietly(src)
                _unlink_quietly(sound)
            if not line.startswith("OK"):
                _unlink_quietly(part)
                raise ValueError("the sound could not be read: " + (line[4:] if line.startswith("ERR") else
                                                                     "the vision encoder stopped"))
            os.replace(part, out)
            rows = audio_rows(line)
            self.audios[key] = rows
            blob, _ = self._remember(key, out, rows.rows)
            return blob, rows

    def _enca(self, sound: Path, out: Path) -> str:
        """One ENCA round trip with the sidecar: its `OK <rows> <ms>` or `ERR ...` line."""
        if self.proc is None:
            self.stopped = True
            return ""
        try:
            self.proc.stdin.write(f"ENCA {_enc_path(sound)} {_enc_path(out)}\n")
            self.proc.stdin.flush()
        except (OSError, ValueError):
            self.stopped = True
            self._cleanup_proc()
            return ""
        try:
            line = self._readline(VISION_ENCODE_S, "the sound could not be read").strip()
        except RuntimeError as e:
            self.stopped = True
            self._cleanup_proc()
            raise ValueError(str(e)) from None
        if not line:
            self.stopped = True
            self._cleanup_proc()
        return line

    def _encv(self, video: Path, out: Path, words: str) -> str:
        """One ENCV round trip with the sidecar: its `OK <groups> ...` or `ERR ...` line."""
        if self.proc is None:
            self.stopped = True
            return ""
        try:
            self.proc.stdin.write(f"ENCV {_enc_path(video)} {_enc_path(out)} {words}".rstrip() + "\n")
            self.proc.stdin.flush()
        except (OSError, ValueError):                   # pipe broken: the sidecar stopped
            self.stopped = True
            self._cleanup_proc()
            return ""
        try:
            line = self._readline(VISION_ENCODE_S, "the video could not be read").strip()
        except RuntimeError as e:
            self.stopped = True
            self._cleanup_proc()
            raise ValueError(str(e)) from None
        if not line:
            self.stopped = True
            self._cleanup_proc()
        return line

    def _pin(self, key: str, pins: list[str]) -> None:
        self.pinned[key] = self.pinned.get(key, 0) + 1
        pins.append(key)
        if key in self.cache:
            self.cache[key] = self.cache.pop(key)

    def _encode_pinned(self, images: list[bytes], pins: list[str]) -> list[tuple[bytes, int]]:
        return [self._encode_one(data, pins) for data in images]

    def _encode_one(self, data: bytes, pins: list[str]) -> tuple[bytes, int]:
        rkey = hashlib.sha256(data).hexdigest()[:32]
        raw_keys = getattr(self, "raw_keys", {})
        with self.lock:
            nkey = raw_keys.get(rkey)
            if nkey is not None:
                blob = self._read_verified(nkey)
                if blob is not None:
                    self._pin(nkey, pins)
                    return blob, self.cache[nkey][1]
        if nkey is not None:
            data = self.normalize(data)
            key = hashlib.sha256(data).hexdigest()[:32]
        else:
            key = rkey
        with self.lock:
            self._pin(key, pins)
            blob = self._read_verified(key)
            if blob is not None:
                return blob, self.cache[key][1]
            # the image and the encoder's answer are written under names of this attempt: the encoder holds the image
            # while it reads it, so a second attempt at the same image must not write under that open handle
            tag = uuid.uuid4().hex[:8]
            directory = self._ensure_workdir()
            img, part, out = directory / f"{key}-{tag}.img", directory / f"{key}-{tag}.part", directory / f"{key}.sve"
            img.write_bytes(data)
            try:
                line = self._enc(img, part)
            finally:                                                   # also when the pipe is gone
                _unlink_quietly(img)
            if not line.startswith("OK"):
                _unlink_quietly(part)
                raise ValueError("the image could not be read: " + (line[4:] if line.startswith("ERR") else
                                                                     "the vision encoder stopped"))
            os.replace(part, out)                                      # published whole: a reader never sees half of it
            return self._remember(key, out, int(line.split()[1]))

    def _enc(self, img: Path, out: Path) -> str:
        """One ENC round trip with the sidecar: its `OK <n> ...` or `ERR ...` line."""
        if self.proc is None:
            self.stopped = True
            return ""
        try:
            self.proc.stdin.write(f"ENC {_enc_path(img)} {_enc_path(out)}\n")
            self.proc.stdin.flush()
        except (OSError, ValueError):                   # pipe broken: the sidecar stopped
            self.stopped = True
            self._cleanup_proc()
            return ""
        try:
            line = self._readline(VISION_ENCODE_S, "the image could not be read").strip()
        except RuntimeError as e:                       # silent: the encoder was ended
            self.stopped = True                         # alive() is False, so the next request starts it again
            self._cleanup_proc()
            raise ValueError(str(e)) from None
        if not line:
            self.stopped = True
            self._cleanup_proc()
        return line

    def _remember(self, key: str, out: Path, n: int) -> tuple[bytes, int]:
        """Publish an encoder's answer: read and digest its bytes ONCE, and hand them back, so the request that
        published them sends the very bytes it verified rather than trusting a later read of a Low-writable file."""
        blob = out.read_bytes()
        self.cache[key] = (out, n, len(blob), hashlib.sha256(blob).hexdigest())
        self.cache_bytes += len(blob)
        if getattr(self, "media_cache", False):
            self._verified_blobs[key] = blob
        self._evict()
        return blob, n

    def _read_verified(self, key: str) -> bytes | None:
        """A cache hit as the verified bytes the request will send, or None to fall through to a re-encode.
        The diagnostic memory cache retains the immutable publish bytes under the same eviction budget. Disk changes
        cannot alter those bytes. Otherwise the file is
        read ONCE and its digest checked against the one taken at publish, and it is THIS read's bytes the caller writes
        into its combined file, so a same-user Low process that swaps the cached .sve after this point cannot change what
        the model receives for this request. Residuals provenance cannot close while the scratch dir is Low-writable (the
        shipped encoder is unsigned, so the dir must be Low): a process that races the server's FIRST read of the answer
        at publish blesses its own digest, and the transient req-*.sve the engine reads back is written into the same
        Low dir. Both share the root cause of needing the Low dir at all, and are not closed by this check."""
        entry = self.cache.get(key)
        if entry is None:
            return None
        if getattr(self, "media_cache", False):
            blob = self._verified_blobs.get(key)
            if blob is not None:
                return blob
        try:
            blob = entry[0].read_bytes()
        except OSError:
            self._forget(key)
            return None
        if hashlib.sha256(blob).hexdigest() != entry[3]:
            self._forget(key)
            return None
        return blob

    def _forget(self, key: str) -> None:
        """Drop a cache entry and its file when provenance fails. The caller's pin is left in place, so the image is
        re-encoded rather than left missing under a request that is already using it."""
        getattr(self, "_media_handles", {}).pop(key, None)
        getattr(self, "_verified_blobs", {}).pop(key, None)
        entry = self.cache.pop(key, None)
        if entry is not None:
            _unlink_quietly(entry[0])
            self.cache_bytes -= entry[2]
            self.videos.pop(key, None)

    def _evict(self) -> None:
        limit = getattr(self, "cache_limit_bytes", None)
        if limit is None:
            limit = VISION_CACHE_BYTES
        for k in [k for k in self.cache if k not in self.pinned]:
            if self.cache_bytes <= limit:
                break
            getattr(self, "_media_handles", {}).pop(k, None)
            getattr(self, "_verified_blobs", {}).pop(k, None)
            path, _, size, _ = self.cache.pop(k)
            _unlink_quietly(path)
            self.cache_bytes -= size
            self.videos.pop(k, None)
            self.audios.pop(k, None)

    def _quit(self):
        with self.lock:                                   # the encodes write under it: QUIT must not split one
            proc = self.proc
            if proc is None:
                return
            try:
                if proc.poll() is None:
                    proc.stdin.write("QUIT\n")
                    proc.stdin.flush()
                    proc.stdin.close()
                    proc.wait(timeout=10)
            except Exception:
                pass
            self._cleanup_proc(proc)

    def close(self):
        """Shutdown: the encoder quits, and its work folder goes with the embeddings cached in it."""
        self._quit()
        if getattr(self, "_owns_log", False) and getattr(self, "_log", None) is not None:
            try:
                self._log.close()
            except OSError:
                pass
            self._log = None
        self._close_workdir()


class EngineVision(Vision):
    """The encoder inside the engine process (`--vision dynamic`): `ENC` lines go over the engine's own pipe, the engine
    borrows expert-cache slots for the encode and gives them back. Same cache, same files as the sidecar's."""
    in_engine = True

    def __init__(self, cfg: dict):
        self.mode = "dynamic"
        self._init_workdir(cfg.get("engine_bin"))       # the engine process writes the .part: gate on its image label
        self.engine = None                              # set by attach() once the engine exists
        self.stopped = False
        self.ready_s = 0.0
        self.lock = threading.Lock()
        self.cache: dict[str, tuple[Path, int, int, str]] = {}
        self.cache_bytes = 0
        cache_mib = cfg.get("cache_mib")
        self.cache_limit_bytes = (max(1, int(cache_mib)) << 20) if cache_mib is not None else None
        self.media_cache = bool(cfg.get("media_cache", False))
        self._verified_blobs: dict[str, bytes] = {}
        self._media_handles: dict[str, str] = {}
        self.pinned: dict[str, int] = {}
        self.videos: dict[str, VideoRows] = {}
        self.audios: dict[str, AudioRows] = {}
        self.raw_keys: dict[str, str] = {}

    def attach(self, engine) -> None:
        with self.lock:
            self._media_handles.clear()
            self.engine = engine

    def video_state(self):
        """Whether the engine's encoder reads video, from its start lines; None before the engine has run."""
        return getattr(self.engine, "video", None)

    def _encv(self, video: Path, out: Path, words: str) -> str:
        """ENCV over the engine's own pipe: the engine borrows its slots once for the video's groups."""
        return self.engine.encode_video(video, out, words)

    def _enca(self, sound: Path, out: Path) -> str:
        """ENCA over the engine's own pipe: the live conversation's ears read the sound file."""
        return self.engine.encode_audio(sound, out)

    def alive(self) -> bool:                            # the engine's life is the engine's business
        return True

    def unload(self):
        """The engine unloads itself; encoded images stay cached on disk."""

    def restart(self):
        pass

    def close(self):
        """Shutdown: the work folder goes with the embeddings cached in it."""
        self._close_workdir()

    def _encode_pinned(self, images: list[bytes], pins: list[str]) -> list[tuple[bytes, int]]:
        """Every image not cached yet goes to the engine in one ENC, so it borrows its slots once."""
        keys, datas = [], {}                              # each key is pinned where it is known; datas[k] hashes to k
        results = {}                                      # key -> (verified bytes, tokens): the read the model gets
        raw_keys = getattr(self, "raw_keys", {})
        rkeys = [hashlib.sha256(data).hexdigest()[:32] for data in images]
        need_norm = []
        with self.lock:
            for i, (data, rkey) in enumerate(zip(images, rkeys)):
                nkey = raw_keys.get(rkey)
                if nkey is None:
                    keys.append(rkey)
                    datas[rkey] = data
                    self._pin(rkey, pins)
                    continue
                # read() left these bytes as they came, so only the cached answer can stand for them: it is read
                # here, as on the sidecar path. Without it the image is normalized again, never encoded as it came.
                if nkey not in results:
                    blob = self._read_verified(nkey)
                    if blob is not None:
                        results[nkey] = (blob, self.cache[nkey][1])
                if nkey in results:
                    keys.append(nkey)
                    self._pin(nkey, pins)
                else:
                    keys.append(None)
                    need_norm.append((i, data, rkey))
        normalized = [(i, rkey, self.normalize(data)) for i, data, rkey in need_norm]
        with self.lock:
            for i, rkey, data in normalized:
                key = hashlib.sha256(data).hexdigest()[:32]
                raw_keys[rkey] = key
                keys[i] = key
                datas[key] = data
                self._pin(key, pins)
            todo = []
            for k in dict.fromkeys(keys):
                if k in results:
                    continue
                blob = self._read_verified(k)
                if blob is None:
                    todo.append(k)
                else:
                    results[k] = (blob, self.cache[k][1])
            if not todo:
                return [results[k] for k in keys]
            # per attempt, as on the sidecar path: the engine holds an image while it reads it
            tag = uuid.uuid4().hex[:8]
            directory = self._ensure_workdir()
            jobs = [(directory / f"{k}-{tag}.img", directory / f"{k}-{tag}.part") for k in todo]
            try:
                for (img, _), k in zip(jobs, todo):
                    img.write_bytes(datas[k])
                register = self.media_cache and getattr(self.engine, "info", {}).get("media_cache") == 1
                lines = self.engine.encode_images(jobs, register=True) if register else self.engine.encode_images(jobs)
                for k, (_, part), line in zip(todo, jobs, lines):
                    n = int(line.split()[1])              # an ERR line raises here, as it did before
                    out = directory / f"{k}.sve"
                    os.replace(part, out)                 # published whole: a reader never sees half of it
                    results[k] = self._remember(k, out, n)
                    handle = next((w[6:] for w in line.split() if w.startswith("media=")), None)
                    if register and handle:
                        self._media_handles[k] = handle
            finally:
                for img, part in jobs:
                    _unlink_quietly(img)
                    _unlink_quietly(part)
            return [results[k] for k in keys]


def gpu_text(value) -> str:
    """A gpu setting as the engine reads it: "" (unset) or the text; a config may give a number or a list of them."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return ",".join(str(x).strip() for x in value)
    return str(value).strip()


GPU_MODES = ("peer", "split", "tensor", "pool")


def check_gpu(value, mode=None, share=None) -> None:
    """ValueError with the engine's text unless gpu, gpu-mode and gpu-share read as settings. What needs the cards (`all`)
    or the model is left to the engine's --gpu-plan."""
    text, mode_text, share_text = gpu_text(value), gpu_text(mode), gpu_text(share)
    cards = None                                    # how many cards gpu names; None: not known without the engine
    if text == "":
        cards = 1
    elif text != "all":
        items = [x.strip() for x in text.split(",")]
        if not all(x.isdigit() for x in items) or len(set(int(x) for x in items)) != len(items):
            raise ValueError(f'gpu "{text}": expected a card number like 0, a list like 0,1 (the first is the main card), '
                             "or all; see docs/configuration/gpus.md")
        cards = len(items)
    if mode_text and mode_text not in GPU_MODES:
        raise ValueError(f'gpu-mode "{mode_text}": expected peer, split, tensor or pool; see docs/configuration/gpus.md')
    shown = text or "0"
    if cards is not None and cards > 1 and not mode_text:
        raise ValueError(f"gpu {text} names {cards} cards: set gpu-mode to peer, split or tensor; see docs/configuration/gpus.md")
    if cards == 1 and mode_text:
        raise ValueError(f'gpu-mode {mode_text}: gpu names one card (gpu "{shown}"); a mode needs two or more')
    if cards == 1 and share_text:
        raise ValueError(f'gpu-share: gpu names one card (gpu "{shown}"); shares need two or more')
    if mode_text == "pool" and share_text:
        raise ValueError("gpu-share is unavailable with gpu-mode pool: each GPU runs a full replica")
    if share_text:
        items = [x.strip() for x in share_text.split(",")]
        try:
            numbers = [float(x) for x in items]
        except ValueError:
            numbers = []
        if not numbers or not all(n > 0 and n != float("inf") for n in numbers) or (cards is not None and len(numbers) != cards):
            n = f" ({cards} cards)" if cards is not None else ""
            raise ValueError(f'gpu-share "{share_text}": expected one positive number per card of gpu{n}, like 3,1')


def gpu_list(cfg: dict) -> list:
    """The cards the engine runs on, main first, as CUDA_VISIBLE_DEVICES names them (nvidia-smi numbers, or a UUID
    where the environment gave one); [] when none was chosen (the mock engine)."""
    g = gpu_text(cfg.get("gpu"))
    if g in ("", "all"):
        return []
    return [int(x) if x.isdigit() else x for x in (w.strip() for w in g.split(",")) if x]


def gpus_in_play(cfg: dict, args: list[str] | None = None) -> list[int]:
    """The nvidia-smi numbers of the GPUs the engine uses, its main card first; [0] if none."""
    smi = [i for i in cfg.get("gpu_smi") or [] if isinstance(i, int) and i >= 0]
    if smi:
        return smi
    return [i for i in gpu_list(cfg) if isinstance(i, int)] or [0]


def engine_args(cfg: dict) -> list[str]:
    """The engine arguments the model file carries."""
    return list(cfg["args"])


def live_card(cfg: dict) -> None:
    """--live-gpu names a card as nvidia-smi does; the engine sees only its own cards, numbered from 0, and this one behind them."""
    args, cards = cfg["args"], gpus_in_play(cfg)
    if "--live-gpu" not in args:
        return
    at = len(args) - args[::-1].index("--live-gpu")
    card = int(args[at])
    if card not in cards:
        cfg["live_gpu"] = card
        cards = [*cards, card]
    cfg["args"] = [*args[:at], str(cards.index(card)), *args[at + 1:]]


def child_env(cfg: dict) -> dict:
    """The engine environment: only the --gpu cards (and --live-gpu's) are visible."""
    env = dict(os.environ)
    if gpu_list(cfg):                              # number cards as nvidia-smi does
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"      # CUDA's default order differs
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in [*gpu_list(cfg), *([cfg["live_gpu"]] if "live_gpu" in cfg else [])])
    if cfg.get("ram_table_share"):
        env["XOLOTL_RAM_TABLE_SHARE"] = str(cfg["ram_table_share"])
    return env


VISION_MODES = ("off", "dynamic", "cpu")
VISION_USAGE = "vision: use one of " + ", ".join(VISION_MODES) + " or a GPU number, as nvidia-smi numbers them"


def vision_mode(value) -> str:
    """The --vision setting: one of VISION_MODES (None: "off") or a GPU number as a string (the sidecar's own
    card); booleans and anything else are a ValueError."""
    if value is None:
        return "off"
    text = str(value).strip().lower()
    if text in VISION_MODES:
        return text
    if text.isascii() and text.isdigit():                 # odd Unicode digits are the error, not int()'s guess
        return str(int(text))
    raise ValueError(f"{VISION_USAGE} (got {value!r})")


def vision_card(mode) -> int | None:
    """The GPU number a vision mode names (the sidecar's own card); None for off, dynamic and cpu."""
    text = str(mode).strip()
    return int(text) if text.isascii() and text.isdigit() else None


def vision_env(env: dict, mode) -> dict:
    """The encoder process's environment: a GPU-numbered vision mode runs the sidecar on that card alone; the
    other modes inherit the engine's environment."""
    card = vision_card(mode)
    if card is None:
        return env
    env = dict(env)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(card)
    return env


def gpu_card_name(index: int) -> str | None:
    """A card's name from one nvidia-smi query; None if unavailable."""
    try:
        out = subprocess.run(["nvidia-smi", "-i", str(index), "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=5)
        name = out.stdout.strip().splitlines()[0].strip() if out.returncode == 0 and out.stdout.strip() else ""
    except (OSError, subprocess.SubprocessError):
        return None
    return name.removeprefix("NVIDIA GeForce ").removeprefix("NVIDIA ") or None


def vision_item(vision: dict | None, cfg: dict) -> str | None:
    """The startup item for image input: where the encoder runs; None when it is off."""
    if not vision:
        return None
    gpu = vision_card(vision.get("mode") or "cpu")
    if gpu is not None:
        return f"vision=gpu{gpu}"
    if vision.get("mode") == "dynamic":
        listed = gpu_list(cfg)
        return f"vision=gpu{listed[0] if listed else 0}"
    return "vision=cpu"
