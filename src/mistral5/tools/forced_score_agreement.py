#!/usr/bin/env python3
"""Teacher forcing: does the same token stream score the same under two placements?

Opus's Test 2.  The risk with an adaptive tier is not that the answer changes (a near-tie flip is
expected when an expert moves between the card's dp4a and the CPU's Q8_0) but that a slot is
overwritten while a kernel still reads it, which corrupts the row instead of nudging it.

So: run a prompt once to get its token stream, then force that EXACT stream through both builds and
compare the logprobs at every position.  Pure numeric noise stays under ~0.05 nats; anything near 1
nat means corruption.

The engine's own 'score=N' mode scores a token stream from position N (teacher forced), writing
"pos<TAB>target<TAB>nll<TAB>lse<TAB>id:logprob..." a line per position.

Usage:
  python3 tools/forced_score_agreement.py REF_BIN NEW_BIN --model FILE.basalt --tokens-file F
      [--tokens N] [-- --engine args]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def read_ids(path: Path) -> list[int]:
    text = path.read_text().strip()
    if "," in text:
        return [int(t) for t in text.replace("\n", ",").split(",") if t.strip()]
    return [int(t) for t in text.split()]


def session(binary: str, args: list[str], out_path: Path, script: list[str]) -> list[str]:
    """One engine session: the script lines in, the engine's stdout back."""
    err = open(str(out_path) + ".err", "w")
    proc = subprocess.Popen([binary, "--serve", *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=err, text=True, bufsize=1)
    got: list[str] = []
    try:
        for line in proc.stdout:
            if line.startswith("READY"):
                break
        else:
            return []
        for s in script:
            proc.stdin.write(s + "\n")
            proc.stdin.flush()
            # the engine prints a T line per generated token, then the DONE line
            for line in proc.stdout:
                line = line.rstrip("\n")
                if line.startswith("T "):
                    got.append(line)
                    continue
                if line.startswith("DONE") or line.startswith("ERR"):
                    got.append(line)
                    break
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.wait(timeout=180)
    except (BrokenPipeError, subprocess.TimeoutExpired):
        pass
    finally:
        if proc.poll() is None:
            proc.kill()
        err.close()
    return got


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("new")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens-file", required=True)
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--score-from", type=int, default=1)
    a, extra = ap.parse_known_args()
    engine_args = [x for x in extra if x != "--"]

    ids = read_ids(Path(a.tokens_file))
    import tempfile
    with tempfile.TemporaryDirectory(prefix="basalt-forced") as tmp:
        scratch = Path(tmp)

        # 1. the new build generates the stream
        gen = session(a.new, ["--model", a.model, *engine_args], scratch / "forced-new.out",
                      [f"GEN {a.tokens} temperature=0 {','.join(str(i) for i in ids)}"])
        stream = []
        for line in gen:
            if line.startswith("T "):
                stream.append(int(line.split()[1]))
        if not stream:
            print("the new build generated nothing")
            return 2
        print(f"  the stream: {len(stream)} tokens")

        # 2. both builds score that exact stream (teacher forced)
        forced = ids + stream
        outs = {}
        for tag, binary in (("ref", a.ref), ("new", a.new)):
            out_file = scratch / f"forced-score-{tag}.tsv"
            if out_file.exists():
                out_file.unlink()
            args = ["--model", a.model, *engine_args, "--ppl-out", str(out_file)]
            session(binary, args, scratch / f"forced-{tag}.out",
                    [f"GEN 1 temperature=0 score={a.score_from} score_top=256 {','.join(str(i) for i in forced)}"])
            outs[tag] = out_file

        # 3. the comparison
        rows = {}
        for tag in ("ref", "new"):
            got = {}
            if not outs[tag].exists():
                print(f"  the {tag} build wrote no score file")
                return 2
            for line in outs[tag].read_text().splitlines():
                parts = line.split("\t")
                if len(parts) < 4:
                    continue
                pos = int(parts[0])
                alts = {}
                for f in parts[4:]:
                    if ":" in f:
                        tid, _, val = f.partition(":")
                        alts[int(tid)] = float(val)
                got[pos] = {"target": int(parts[1]), "nll": float(parts[2]), "alts": alts}
            rows[tag] = got

    common = sorted(set(rows["ref"]) & set(rows["new"]))
    if not common:
        print("  the two builds scored no common position")
        return 2
    max_nll = 0.0
    max_lp = 0.0
    at_max = None
    flips = []
    for pos in common:
        r, n = rows["ref"][pos], rows["new"][pos]
        d_nll = abs(r["nll"] - n["nll"])
        if d_nll > max_nll:
            max_nll = d_nll
            at_max = pos
        shared = set(r["alts"]) & set(n["alts"])
        for tid in shared:
            d = abs(r["alts"][tid] - n["alts"][tid])
            if d > max_lp:
                max_lp = d
        # the target's own logprob: the one that matters
        rt = r["alts"].get(r["target"])
        nt = n["alts"].get(n["target"])
        if rt is not None and nt is not None:
            d = abs(rt - nt)
            if d > max_lp:
                max_lp = d
        if r["target"] != n["target"]:
            flips.append(pos)

    print(f"  the positions compared: {len(common)}")
    print(f"  the largest |dNLL| (the whole row's log-partition): {max_nll:.4g} at position {at_max}")
    print(f"  the largest |dlogprob| over a shared token: {max_lp:.4g}")
    print(f"  the positions whose target differs: {len(flips)} {flips[:8]}")
    verdict = "OK (numeric noise)" if max_nll < 0.05 else ("SUSPECT" if max_nll < 1.0 else "CORRUPTION")
    print(f"  the verdict: {verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
