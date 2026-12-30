"""Diarisation for the live conversation, run in an interpreter that has pyannote and faster-whisper (serve/omni/diarize.py).

The server's own Python is stdlib only. Started by Diariser when the libraries are in another interpreter (QUETZA_DIAR_PYTHON, or
python3 on PATH such as ~/anaconda3/bin/python3). Reads from stdin a 4-byte little-endian length then that many bytes of float32
16 kHz sound; writes one JSON line per look (the list of turns, or {"error": ...}). The models load on the first look.
"""
import json
import struct
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402

from serve.omni.diarize import diarise, load_models  # noqa: E402


def main():
    pipe, whisper = load_models()
    stdin = sys.stdin.buffer
    while True:
        head = stdin.read(4)
        if len(head) < 4:
            break
        (n,) = struct.unpack("<I", head)
        body = stdin.read(n)
        if len(body) < n:
            break
        x = np.frombuffer(body, dtype="<f4")
        try:
            out = diarise(x, pipe, whisper)
        except Exception as e:                    # a failed look never ends the conversation
            out = {"error": f"{type(e).__name__}: {e}"}
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
