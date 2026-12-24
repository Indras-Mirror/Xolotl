#!/usr/bin/env python3
"""Feeds finished answers to a running engine that collects state means: the first half of making an Xolotl Focus file.

    XOLOTL_STATE_MEANS=means.bin:128821,128822 xolotl-ada serve MODEL.xolotl --port 8170 ...
    python src/ada/tools/focus/capture.py traces.jsonl means.bin --url http://127.0.0.1:8170

traces.jsonl holds one JSON object a line: "q" (the question), "reasoning" and "content" (the answer), of answers that are right.
Take them from the model you want yours to think like: ours are from DeepSeek's API. 200 traces are plenty, and take a few minutes.
"""
import argparse
import json
import os
import struct
import sys
import time
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from serve.models import deepseek41_encoding  # noqa: E402


def collected(path: str) -> tuple[int, int]:
    """Thinking tokens collected so far: (the rest, the last ones before the end of thinking)."""
    with open(path, "rb") as f:
        if f.read(4) != b"STM1":
            raise SystemExit(f"{path}: not a state means file")
        f.seek(12)
        rest, tail = struct.unpack("<2d", f.read(16))
    return int(rest), int(tail)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traces")
    ap.add_argument("means", help="the FILE of XOLOTL_STATE_MEANS")
    ap.add_argument("--url", default="http://127.0.0.1:8170")
    ap.add_argument("-n", type=int, default=200, help="traces to read")
    ap.add_argument("--min-chars", type=int, default=1800, help="leave out traces with less reasoning than this")
    a = ap.parse_args()

    marks = ("<think>", "</think>")
    with open(a.traces) as f:
        traces = [json.loads(line) for line in f if line.strip()]
    traces = [t for t in traces if len(t["reasoning"]) >= a.min_chars and not any(m in t["reasoning"] for m in marks)][: a.n]
    if not traces:
        raise SystemExit("no trace is long enough")
    if os.path.exists(a.means):
        raise SystemExit(f"{a.means} is there already: remove it and start the engine again, the sums go on over a whole run")

    t0, tokens = time.time(), 0
    for i, t in enumerate(traces):
        effort = "low" if i % 2 else "high"
        p = deepseek41_encoding.encode_messages([{"role": "user", "content": t["q"]}], thinking_mode="thinking", reasoning_effort=effort)
        if not p.endswith("<think>"):
            p += "<think>"
        p += t["reasoning"] + "</think>" + t["content"][:200]
        body = json.dumps({"prompt": p, "max_tokens": 1, "temperature": 0}).encode()
        req = urllib.request.Request(a.url + "/v1/completions", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            tokens += json.load(r)["usage"]["prompt_tokens"]
        if i == min(4, len(traces) - 1) and not os.path.exists(a.means):
            raise SystemExit("nothing is collected: was the engine started with XOLOTL_STATE_MEANS?")
        if i % 50 == 49:
            print(f"{i + 1} traces, {tokens} tokens, {time.time() - t0:.0f} s", flush=True)
    rest, tail = collected(a.means)
    print(f"{len(traces)} traces, {tokens} tokens in {time.time() - t0:.0f} s; {rest + tail} thinking tokens collected, {tail} of them right before the end")


if __name__ == "__main__":
    main()
