"""Who is speaking during a live conversation: an optional helper for /v1/live (`open` with "diarise": true).

The client's sound already comes in on the live socket (16 kHz FP32, binary 'a'). This thread keeps the last few seconds of it and, every
few seconds, finds who speaks when (pyannote's speaker diarisation pipeline), labels each speaker's gender by the median pitch of that
speaker's turns, and transcribes each turn (faster-whisper). One `speaker` event goes out per turn, and one `overlap` event where two
speakers talk at once. Everything runs on the CPU: the conversation's model is not touched.

The libraries are optional. Without them the helper says so once in the server's log and the conversation runs exactly as before.
The server's own Python is stdlib only; when the libraries live in another interpreter (QUETZA_DIAR_PYTHON, or python3 on PATH
such as ~/anaconda3/bin/python3), each look runs in diarize_worker.py under that interpreter instead.
"""
from __future__ import annotations

import json
import os
import queue
import struct
import subprocess
import sys
import threading
import time
import warnings

RATE = 16000
WINDOW_S = 6.0          # how much new sound before a look
TAIL_S = 12.0           # how much sound one look examines: the last of it
OVERLAP_MIN_S = 0.3     # two speakers at once for at least this long is an overlap
MALE_BELOW_HZ = 165.0   # median pitch under this: male


def _numpy():
    import numpy
    return numpy


def f0_median(x, sr=RATE, fmin=70.0, fmax=350.0):
    """Median fundamental frequency (Hz) of the voiced 40 ms frames, by autocorrelation; 0 when it is silent."""
    np = _numpy()
    n, hop = int(0.04 * sr), int(0.02 * sr)
    if len(x) < n:
        return 0.0
    vals = []
    for s in range(0, len(x) - n, hop):
        f = x[s:s + n]
        if float(np.sqrt(np.mean(f * f))) < 0.01:
            continue
        f = f - f.mean()
        ac = np.correlate(f, f, "full")[n - 1:]
        if ac[0] <= 0:
            continue
        lo, hi = int(sr / fmax), int(sr / fmin)
        k = lo + int(np.argmax(ac[lo:hi]))
        if ac[k] / ac[0] > 0.45:
            vals.append(sr / k)
    return float(np.median(vals)) if vals else 0.0


def gender_of(pitch: float) -> str:
    if pitch <= 0:
        return "?"
    return "male" if pitch < MALE_BELOW_HZ else "female"


def diarise(x, pipe, whisper) -> list[dict]:
    """Turns of a sound (float32, 16 kHz) as [{start, end, speaker, gender, text, overlap}], times in seconds from its start."""
    import torch
    gen = pipe({"waveform": torch.from_numpy(x).unsqueeze(0), "sample_rate": RATE})
    try:                                    # pyannote 4: the pipeline is a generator function; one input's result is its return value
        out = next(gen)
    except StopIteration as e:
        out = e.value
    sd = getattr(out, "speaker_diarization", out)   # DiarizeOutput (4.x) or an Annotation (3.x)
    raw = sorted((float(seg.start), float(seg.end), spk) for seg, _tr, spk in sd.itertracks(yield_label=True))
    turns, speakers = [], sorted({t[2] for t in raw})
    pitch = {}
    for spk in speakers:
        parts = [x[int(a * RATE):int(b * RATE)] for a, b, s in raw if s == spk and b - a >= 0.2]
        pitch[spk] = f0_median(_numpy().concatenate(parts)) if parts else 0.0
    for a, b, spk in raw:
        if b - a < 0.2:
            continue
        seg = x[int(a * RATE):int(b * RATE)]
        words, _info = whisper.transcribe(seg, language="en", beam_size=1)
        text = " ".join(w.text.strip() for w in words).strip()
        overlap = any(s != spk and min(b, b2) - max(a, a2) >= OVERLAP_MIN_S for a2, b2, s in raw)
        turns.append({"start": round(a, 2), "end": round(b, 2), "speaker": spk, "gender": gender_of(pitch[spk]),
                      "pitch": round(pitch[spk], 1), "text": text, "overlap": overlap})
    return turns


def load_models():
    """The pyannote pipeline and the whisper model, both on the CPU."""
    warnings.filterwarnings("ignore")
    from pyannote.audio import Pipeline
    from faster_whisper import WhisperModel
    token = os.environ.get("HF_TOKEN") or _hf_token()
    pipe = Pipeline.from_pretrained(os.environ.get("QUETZA_DIAR_MODEL", "pyannote/speaker-diarization-community-1"), token=token)
    whisper = WhisperModel(os.environ.get("QUETZA_DIAR_WHISPER", "large-v3-turbo"), device="cpu", compute_type="int8")
    return pipe, whisper


def _other_python():
    """An interpreter that has pyannote and faster-whisper, or None."""
    import shutil
    cands = [os.environ.get("QUETZA_DIAR_PYTHON"), shutil.which("python3"), os.path.expanduser("~/anaconda3/bin/python3"),
             os.path.expanduser("~/miniconda3/bin/python3")]
    for p in cands:
        if not p or not os.access(p, os.X_OK) or os.path.realpath(p) == os.path.realpath(sys.executable):
            continue
        try:
            r = subprocess.run([p, "-c", "import pyannote.audio, faster_whisper"], capture_output=True, timeout=120)
            if r.returncode == 0:
                return p
        except Exception:
            pass
    return None


class Diariser:
    """The conversation's ear for who is speaking. `emit(dict)` gets each event; `feed(bytes)` takes the client's sound (FP32 16 kHz)."""

    def __init__(self, emit):
        self.emit, self.queue = emit, queue.Queue(maxsize=2)
        self.lock = threading.Lock()
        self.buf = bytearray()                 # the last TAIL_S + WINDOW_S seconds of sound, as bytes
        self.total = 0                         # bytes fed so far
        self.fed_since = 0.0                   # seconds fed since the last look
        self.t0 = time.time()
        self.stopped = False
        self.ready = False
        self.reported = 0.0                    # conversation time up to which the turns were sent (looks overlap, so they repeat)
        self.why = ""
        self.pipe = self.whisper = None
        self.worker = None                     # Popen of diarize_worker.py when another interpreter has the libraries
        self.thread = threading.Thread(target=self._run, daemon=True, name="live-diarise")
        self.thread.start()

    def feed(self, pcm: bytes) -> None:
        if self.stopped:
            return
        with self.lock:
            self.buf += pcm
            self.total += len(pcm)
            keep = int((TAIL_S + WINDOW_S + 1) * RATE * 4)
            if len(self.buf) > keep:
                del self.buf[:len(self.buf) - keep]
            self.fed_since += len(pcm) / 4.0 / RATE
            if self.fed_since < WINDOW_S:
                return
            self.fed_since = 0.0
            tail = bytes(self.buf[-int(TAIL_S * RATE * 4):])
            end_s = self.total / 4.0 / RATE
        try:
            self.queue.put_nowait((tail, end_s))
        except queue.Full:
            pass

    def stop(self) -> None:
        self.stopped = True
        try:
            self.queue.put_nowait(None)
        except queue.Full:
            pass

    def _load(self):
        warnings.filterwarnings("ignore")
        try:
            self.pipe, self.whisper = load_models()
            self.ready = True
            return
        except ImportError as e:
            self.why = f"{type(e).__name__}: {e}"
        py = _other_python()
        if py is None:
            raise ImportError(self.why)
        self.worker = subprocess.Popen([py, str(os.path.join(os.path.dirname(os.path.abspath(__file__)), "diarize_worker.py"))],
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.ready = True

    def _look(self, tail):
        """One look at a sound (FP32 16 kHz bytes): in this Python or in the worker interpreter."""
        if self.worker is not None:
            if len(tail) < RATE * 4:              # under a second: nothing to say
                return []
            try:
                self.worker.stdin.write(struct.pack("<I", len(tail)) + tail)
                self.worker.stdin.flush()
                line = self.worker.stdout.readline()
            except OSError as e:
                raise RuntimeError(f"worker: {e}")
            if not line:
                raise RuntimeError("the worker interpreter ended")
            out = json.loads(line)
            if isinstance(out, dict):
                raise RuntimeError(out.get("error", str(out)))
            return out
        x = _numpy().frombuffer(tail, dtype=_numpy().float32)
        if len(x) < RATE:
            return []
        return diarise(x, self.pipe, self.whisper)

    def _run(self):
        try:
            self._load()
        except Exception as e:                    # optional: no libraries, no model, no network
            self.why = self.why or f"{type(e).__name__}: {e}"
            print(f"[server] live diarise is off: {self.why}", flush=True)
            self.stopped = True
            return
        try:
            self._loop()
        finally:
            if self.worker is not None:           # the conversation ended: the worker interpreter goes too
                try:
                    self.worker.terminate()
                    self.worker.wait(timeout=5)
                except Exception:
                    pass

    def _loop(self):
        while not self.stopped:
            job = self.queue.get()
            if job is None or self.stopped:
                break
            tail, end_s = job
            try:
                turns = self._look(tail)
            except Exception as e:                # a failed look never ends the conversation
                print(f"[server] live diarise: {type(e).__name__}: {e}", flush=True)
                continue
            base = end_s - len(tail) / 4.0 / RATE
            for t in turns:
                end_abs = round(base + t["end"], 2)
                if end_abs <= self.reported + 0.05:   # a turn an earlier look already sent (a new correct one for an old wrong end still goes)
                    continue
                self.reported = end_abs
                self.emit({"event": "speaker", "start": round(base + t["start"], 2), "end": end_abs,
                           "speaker": t["speaker"], "gender": t["gender"], "pitch": t["pitch"], "text": t["text"],
                           "overlap": t["overlap"]})


def _hf_token():
    import os
    path = os.path.expanduser("~/.cache/huggingface/token")
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip() or None
    except OSError:
        return None


def event_line(event: dict) -> str:
    """A server event as the line the conversation's output queue carries (serve/omni/talk.py run_out)."""
    return "LIVE j " + json.dumps(event, ensure_ascii=False)
