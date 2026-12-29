"""Replay three synthetic warehouse chats against one isolated, single-slot Xolotl-Ada server."""

import argparse
import csv
import json
import os
import random
import re
import time
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener


def chat(run):
    """The same six tasks in every run. Vary the first line and records to avoid a whole-chat cache hit."""
    rng = random.Random(5800 + run)
    sites = "York Bristol London Glasgow Liverpool Leeds Cardiff Exeter".split()
    parts = "pumps motors couplings valves gears switches relays springs bearings seals".split()
    rows = []
    for i in range(400):
        ordered = rng.randint(40, 240)
        sent = rng.randint(10, ordered)
        rows.append((1001 + i, rng.choice(sites), rng.choice(parts), ordered, sent, rng.randint(1, 21)))

    messages = [{"role": "system", "content": f"Shift {run}. You check dispatch records for a parts supplier. "
                 "The batches belong to a single ledger. Give just the requested value, without explanation."}]
    start = 0
    for turn, count in enumerate([150, 20, 32, 46, 65, 87]):
        block = rows[start:start + count]
        start += count
        report = [f"Batch {turn}. Each transfer has a unique number. Here are the dispatch slips."]
        for number, site, part, ordered, sent, days in block:
            report.append(f"Transfer {number} to {site}: {ordered} {part} ordered, {sent} sent, "
                          f"delivery in {days} days.")
        a, b = block[count // 3], block[3 * count // 4]
        if turn == 0:
            question = f"Which depot receives transfer {a[0]}? Return the city."
            answer = a[1]
        elif turn == 1:
            question = f"How many items remain to be sent for transfer {b[0]}? Return an integer."
            answer = b[3] - b[4]
        elif turn == 2:
            question = (f"Between transfers {a[0]} and {b[0]}, which arrives sooner? "
                        "Break ties by lower transfer number. Return the transfer number.")
            answer = min((a, b), key=lambda x: (x[5], x[0]))[0]
        elif turn == 3:
            question = f"How many items were sent in transfers {a[0]} and {b[0]} combined? Return an integer."
            answer = a[4] + b[4]
        elif turn == 4:
            question = f"Which parts did transfer {rows[81][0]} in batch 0 contain? Copy the plural noun."
            answer = rows[81][2]
        else:
            question = (f"Of {a[0]} and {b[0]}, which transfer has more items still to send? "
                        "Break ties by lower transfer number. Return the transfer number.")
            answer = min((a, b), key=lambda x: (x[4] - x[3], x[0]))[0]
        messages.append({"role": "user", "content": "\n".join(report + [question])})
        yield messages.copy(), str(answer)
        # One mistake must not change the remaining prompts in just one arm.
        messages.append({"role": "assistant", "content": str(answer)})


def stream(response, start):
    first = finish = timings = usage = None
    answer = []
    for line in response:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        chunk = json.loads(data)
        if "error" in chunk:
            raise RuntimeError("API error in stream")
        if chunk.get("usage"):
            usage = chunk["usage"]
        if chunk.get("timings"):
            timings = chunk["timings"]
        for choice in chunk["choices"]:
            delta = choice["delta"]
            if delta.get("reasoning_content"):
                raise RuntimeError("unexpected reasoning")
            if delta.get("content"):
                if first is None:
                    first = time.perf_counter() - start
                answer.append(delta["content"])
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
    else:
        raise RuntimeError("stream ended before [DONE]")
    if not (timings and usage and finish and first is not None):
        raise RuntimeError("incomplete reply or missing timings")
    if usage["completion_tokens_details"]["reasoning_tokens"]:
        raise RuntimeError("unexpected reasoning tokens")
    return dict(answer="".join(answer).strip(), finish=finish, first_ms=round(first * 1000, 1),
                total_ms=round((time.perf_counter() - start) * 1000, 1),
                cached=timings["cache_n"], fresh=timings["prompt_n"], prompt_ms=timings["prompt_ms"],
                generated=usage["completion_tokens"])


# FileAhead reports a running total for each prompt. Only the last chunk carries its full read volume.
READ = re.compile(r"expert reads of \d+ tokens: .*?(\d+) for the file, .*?"
                  r"this prompt so far: ([\d.]+) GiB in (\d+) ms of reading")
END = re.compile(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms")
PRIOR = re.compile(r"XOLOTL_PROMPT_PRIOR=([\d.]+): prompts lean")


def engine_stats(log, reply, arm, evidence):
    # The stderr reader may flush the summary just after the HTTP response ends.
    deadline = time.monotonic() + 5
    lines = ""
    while time.monotonic() < deadline:
        lines += log.read().decode("utf-8", errors="replace")
        if END.search(lines):
            break
        time.sleep(0.05)
    reads = READ.findall(lines)
    summaries = END.findall(lines)
    for line in lines.splitlines():
        if READ.search(line) or END.search(line) or PRIOR.search(line):
            print(line, file=evidence, flush=True)
    if any(arm != value for value in PRIOR.findall(lines)):
        raise RuntimeError("server announced another prompt prior")
    if len(summaries) != 1 or not reads:
        raise RuntimeError("missing or ambiguous engine log, check --log and run on an idle server")
    total, cached, fresh, ms = map(int, summaries[0])
    if (cached, fresh) != (reply["cached"], reply["fresh"]) or total != cached + fresh:
        raise RuntimeError("engine log and stream token counts differ")
    if abs(ms - reply["prompt_ms"]) > 1:
        raise RuntimeError("engine log and stream times differ")
    return dict(file_gib=float(reads[-1][1]), busy_ms=int(reads[-1][2]),
                wait_ms=sum(int(read[0]) for read in reads))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True, help="http://127.0.0.1:PORT/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--arm", choices=("off", "0.2", "0.5"), required=True,
                        help="label for the server setting, set before startup")
    parser.add_argument("--log", type=Path, required=True, help="engine.log for this instance")
    parser.add_argument("--out", type=Path, required=True, help="new CSV file")
    args = parser.parse_args()
    headers = {"Content-Type": "application/json"}
    if key := os.getenv("OPENAI_API_KEY"):
        headers["Authorization"] = "Bearer " + key
    client = build_opener(ProxyHandler({}))
    fields = ("arm run turn expected answer correct finish first_ms total_ms cached fresh prompt_ms "
              "generated file_gib busy_ms wait_ms error").split()
    with (args.log.open("rb") as log, args.out.open("x", encoding="utf-8", newline="") as out,
          args.out.with_suffix(".txt").open("x", encoding="utf-8") as evidence):
        writer = csv.DictWriter(out, fields, lineterminator="\n")
        writer.writeheader()
        log.seek(0, os.SEEK_END)
        for run in range(1, 4):
            for turn, (messages, expected) in enumerate(chat(run)):
                row = dict(arm=args.arm, run=run, turn=turn, expected=expected)
                body = dict(model=args.model, messages=messages, temperature=0, reasoning_effort="none",
                            max_tokens=24, seed=5, stream=True)
                req = Request(args.base_url.rstrip("/") + "/chat/completions", json.dumps(body).encode(), headers)
                try:
                    start = time.perf_counter()
                    with client.open(req, timeout=300) as response:
                        row.update(stream(response, start))
                    row["correct"] = int(row["answer"] == expected and row["finish"] == "stop")
                    row.update(engine_stats(log, row, args.arm, evidence))
                except Exception as error:
                    row["error"] = type(error).__name__
                    raise
                finally:
                    writer.writerow(row)
                    out.flush()
                    print(row, flush=True)


if __name__ == "__main__":
    main()
