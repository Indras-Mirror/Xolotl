"""A needle in a long prompt through a running Mistral 5 server, greedy: a passphrase hidden at a depth of a filler text of about
N tokens, then the question. Prints the prompt tokens, the answer, the wall time of the read and whether the passphrase came back.

    python tools/mistral5_long_gate.py --base http://127.0.0.1:PORT --tokens 131072 --depths 0.1,0.5,0.9

The filler is numbered lines of changing words, so no stretch repeats; `--tokens` is a target, the server reports the real count."""
import argparse
import json
import random
import sys
import time
import urllib.request

WORDS = "amber river stone lantern copper meadow harbor violet orchard granite ember willow canyon marble thistle falcon quartz".split()


def filler(tokens: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    lines, n = [], 0
    while n < tokens:
        w = [rng.choice(WORDS) for _ in range(6)]
        line = f"Log {len(lines)}: the {w[0]} {w[1]} carried {rng.randrange(10, 9999)} {w[2]} past the {w[3]} {w[4]} near {w[5]}.\n"
        lines.append(line)
        n += 27   # a line is about 27 tokens
    return lines


def ask(base, text, question, timeout):
    body = {"model": "m", "temperature": 0, "max_tokens": 400, "reasoning_effort": "low",
            "messages": [{"role": "user", "content": text + "\n\n" + question}]}
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read().decode())
    return out, time.time() - t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--tokens", type=int, required=True)
    ap.add_argument("--depths", default="0.1,0.5,0.9")
    ap.add_argument("--timeout", type=int, default=3600)
    a = ap.parse_args()
    fail = 0
    for k, d in enumerate(float(x) for x in a.depths.split(",")):
        lines = filler(a.tokens, seed=k)
        code = f"{random.Random(k).choice(WORDS)}-{random.Random(k + 9).choice(WORDS)}-{random.Random(k + 5).randrange(1000, 9999)}"
        lines.insert(int(len(lines) * d), f"NOTE: the secret passphrase is {code}. Remember it.\n")
        out, secs = ask(a.base, "".join(lines), "What is the secret passphrase mentioned in the log above? Answer with the passphrase only.", a.timeout)
        ans = out["choices"][0]["message"].get("content") or ""
        ok = code in ans
        fail += not ok
        print(f"{'ok  ' if ok else 'FAIL'} depth {d}: {out['usage']['prompt_tokens']} prompt tokens in {secs:.0f} s "
              f"({out['usage']['prompt_tokens'] / secs:.0f} tok/s incl. the answer); wanted {code}, got {ans.strip()[:80]!r}", flush=True)
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
