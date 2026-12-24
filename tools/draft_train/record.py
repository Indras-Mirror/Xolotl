#!/usr/bin/env python3
"""Sends the pieces of a text set through a running engine that was started with XOLOTL_PROMPT_RECORD=<dir>.

    record.py --text DIR/train.npz --into DIR/train --url http://127.0.0.1:8150 --tokenizer tokenizer.json [--limit TOKENS]"""
import argparse, json, shutil, sys, time, urllib.request
from pathlib import Path
from records import pieces

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--text", required=True); ap.add_argument("--into", required=True)
ap.add_argument("--url", required=True); ap.add_argument("--tokenizer", required=True); ap.add_argument("--limit", type=int, default=10 ** 9); ap.add_argument("--keep-free-gb", type=float, default=8); a = ap.parse_args()
from tokenizers import Tokenizer
tok = Tokenizer.from_file(a.tokenizer); t0, n, off = time.time(), 0, 0; into = Path(a.into)
for i, (ids, _) in enumerate(pieces(a.text)):
    if n >= a.limit: break
    text = tok.decode(ids.tolist(), skip_special_tokens=False)
    if tok.encode(text, add_special_tokens=False).ids != ids.tolist(): off += 1; continue
    if shutil.disk_usage(into if into.exists() else into.parent).free < a.keep_free_gb * 1e9: sys.exit("stopped: the drive is nearly full")
    r = urllib.request.Request(a.url + "/v1/completions", json.dumps(dict(prompt=text, max_tokens=1, temperature=0)).encode(), {"Content-Type": "application/json"})
    used = json.load(urllib.request.urlopen(r, timeout=600))["usage"]["prompt_tokens"]; n += used
    if i == 0 and not list(into.glob("*.rec")): sys.exit("the engine wrote no record: was it started with XOLOTL_PROMPT_RECORD=%s?" % into)
    if i % 10 == 9: print(f"{i + 1} pieces, {n:,} tokens, {n / (time.time() - t0):.0f} tok/s", flush=True)
print(f"done: {n:,} tokens in {time.time() - t0:.0f} s, {off} pieces left out (their text tokenizes differently)")
