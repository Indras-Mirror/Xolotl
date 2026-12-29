"""Compare DSpark on paired English and Greek prompts via a local Xolotl-Ada server."""

import argparse
import csv
import json
import os
from pathlib import Path
from statistics import median
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request


TASKS = {
    "tide": (
        "Explain to a visitor why the tide comes in and goes out. Describe the Moon's role and a day at the harbour.",
        "Εξήγησε σε έναν επισκέπτη γιατί ανεβαίνει και κατεβαίνει η στάθμη της θάλασσας με την παλίρροια. "
        "Περιέγραψε τον ρόλο της Σελήνης και μια μέρα στο λιμάνι.",
    ),
    "train": (
        "Tell a story about two strangers who miss the last train and find an old map in the waiting room.",
        "Αφηγήσου μια ιστορία για δύο αγνώστους που χάνουν το τελευταίο τρένο και βρίσκουν έναν παλιό χάρτη στην αίθουσα αναμονής.",
    ),
    "garden": (
        "Write a letter to the neighbours proposing a shared garden in an empty courtyard. Discuss cost, care and access.",
        "Γράψε ένα γράμμα στους γείτονες προτείνοντας έναν κοινόχρηστο κήπο σε μια άδεια αυλή. "
        "Ανάφερε το κόστος, τη φροντίδα και την πρόσβαση.",
    ),
    "walk": (
        "Describe a walk through a mountain village after the first snow. Include the sounds, smells and colours.",
        "Περιέγραψε έναν περίπατο σε ένα ορεινό χωριό μετά το πρώτο χιόνι. Ανάφερε τους ήχους, τις μυρωδιές και τα χρώματα.",
    ),
    "photos": (
        "Give a beginner practical advice on organising a box of old family photographs by place and date.",
        "Δώσε σε έναν αρχάριο πρακτικές συμβουλές για το πώς να ταξινομήσει ένα κουτί με παλιές οικογενειακές "
        "φωτογραφίες κατά τόπο και ημερομηνία.",
    ),
    "library": (
        "Compare a quiet reading room and a busy café as places to study. Give examples from a student's week.",
        "Σύγκρινε ένα ήσυχο αναγνωστήριο και μια πολυσύχναστη καφετέρια ως χώρους μελέτης. "
        "Δώσε παραδείγματα από την εβδομάδα ενός φοιτητή.",
    ),
}
STYLE = ("Write at least 300 words in English, in paragraphs without headings.",
         "Γράψε τουλάχιστον 300 λέξεις στα ελληνικά, σε παραγράφους χωρίς επικεφαλίδες.")
METRICS = ("prompt_n", "cache_n", "prompt_ms", "predicted_n", "predicted_ms", "predicted_per_second",
           "draft_n", "draft_n_accepted", "decode_windows", "decode_window_tokens")
FIELDS = ("round", "task", "lang", "finish", "wall_ms", "letters", "target_letters", "thinking", *METRICS, "error")


def schedule():
    # Rotate the tasks between rounds and alternate which language goes first for each task.
    tasks = list(TASKS)
    for r in range(3):
        for i in range(len(tasks)):
            j = (i + 2 * r) % len(tasks)
            task = tasks[j]
            for k in ((0, 1) if (j + r) % 2 == 0 else (1, 0)):
                prompt = f"[{r + 1}{j + 1}] {TASKS[task][k]} {STYLE[k]}"
                yield r + 1, task, ("en", "el")[k], prompt


def measure(opener, args, prompt, lang):
    body = dict(model=args.model, messages=[dict(role="user", content=prompt)], stream=False,
                temperature=0, seed=5, enable_thinking=False, focus=0, max_tokens=192)
    req = urllib.request.Request(args.base_url.rstrip("/") + "/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    if key := os.getenv("OPENAI_API_KEY"):
        req.add_unredirected_header("Authorization", "Bearer " + key)
    start = time.monotonic()
    with opener.open(req, timeout=180) as reply:
        result = json.load(reply)
    elapsed = round(1000 * (time.monotonic() - start), 1)
    choice = result["choices"][0]
    letters = [c for c in choice["message"]["content"] or "" if c.isalpha()]
    script = "GREEK" if lang == "el" else "LATIN"
    matched = sum(unicodedata.name(c, "").startswith(script) for c in letters)
    thinking = result["usage"]["completion_tokens_details"]["reasoning_tokens"]
    row = {k: result["timings"][k] for k in METRICS}
    row.update(finish=choice["finish_reason"], wall_ms=elapsed, letters=len(letters),
               target_letters=matched, thinking=thinking)
    if row["finish"] not in ("stop", "length") or thinking or not letters or matched < .9 * len(letters):
        row["error"] = "check output"
    elif not (row["draft_n"] > 0 and 0 <= row["draft_n_accepted"] <= row["draft_n"]
              and row["decode_windows"] > 0 and row["predicted_per_second"]):
        row["error"] = "check timings"
    return row


def run(args):
    url = urllib.parse.urlsplit(args.base_url)
    if url.scheme != "http" or url.hostname not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit("Use a local http://127.0.0.1:PORT/v1 address.")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with args.out.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for r, task, lang, prompt in schedule():
            try:
                row = measure(opener, args, prompt, lang)
            except urllib.error.HTTPError as e:
                row = {"error": f"HTTP {e.code}"}
            except (OSError, ValueError, IndexError, TypeError, KeyError) as e:
                row = {"error": type(e).__name__}
            writer.writerow(dict(row, round=r, task=task, lang=lang))
            f.flush()
            print(r, task, lang, row.get("error", row.get("predicted_per_second")), flush=True)
            if row.get("error"):
                raise SystemExit("Run stopped. Check the last row before starting a new file.")


def summary(path):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [(int(x["round"]), x["task"], x["lang"]) for x in rows]
    if ids != [x[:3] for x in schedule()] or any(x["error"] for x in rows):
        raise SystemExit("Incomplete run or failed request. No aggregate calculated.")
    gaps = []
    print("task      en %    el %  gap (pp)   en tok/s   el tok/s")
    for task in [*TASKS, "all"]:
        rates, speeds = [], []
        for lang in ("en", "el"):
            group = [x for x in rows if x["lang"] == lang and task in (x["task"], "all")]
            accepted = sum(int(x["draft_n_accepted"]) for x in group)
            rates.append(100 * accepted / sum(int(x["draft_n"]) for x in group))
            speeds.append(median(float(x["predicted_per_second"]) for x in group))
        gap = rates[0] - rates[1]
        print(f"{task:8} {rates[0]:5.1f}   {rates[1]:5.1f}    {gap:+5.1f}      {speeds[0]:5.1f}      {speeds[1]:5.1f}")
        if task != "all":
            gaps.append(gap)
    print(f"Median paired gap (English minus Greek): {median(gaps):+.1f} percentage points")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", help="Local server URL including /v1")
    parser.add_argument("--model", help="Model alias on that server")
    parser.add_argument("--out", type=Path, default=Path("measurements.csv"), help="New CSV for this run")
    parser.add_argument("--summary", type=Path, help="Read an existing CSV without sending requests")
    args = parser.parse_args()
    if not args.summary:
        if not (args.base_url and args.model):
            parser.error("Provide --base-url and --model to run the benchmark.")
        run(args)
    summary(args.summary or args.out)
