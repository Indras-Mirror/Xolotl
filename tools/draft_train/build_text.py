#!/usr/bin/env python3
"""Token sequences to train a drafter on, from the transcripts this PC keeps (Quetza / Claude Code .jsonl). Nothing leaves the PC and no
text is printed: only counts.

    build_text.py --out DIR --tokens 500000 [--model deepseek-flash]

A session becomes the chat text the server would build (long tool results shortened: the drafter learns from what the model wrote), then
pieces of up to --length tokens. `loss` marks the tokens the model wrote. Whole sessions go to the held-out set, never parts of one.
DIR/{train,test}.npz: tokens int32 (all pieces end to end), loss uint8, start int64 (each piece's first token)."""
import argparse, collections, glob, hashlib, json, os, random, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/ada"))


def messages_of(path, models):
    """The session's messages in order, an answer's blocks joined; None when another model wrote part of it."""
    out, by_id = [], {}
    for line in open(path, errors="ignore"):
        try: j = json.loads(line)
        except ValueError: continue
        m = j.get("message")
        if j.get("type") not in ("user", "assistant") or not isinstance(m, dict) or j.get("isSidechain") or j.get("isMeta"): continue
        c = m.get("content"); blocks = [dict(type="text", text=c)] if isinstance(c, str) else [b for b in c or [] if isinstance(b, dict)]
        if m.get("role") == "assistant":
            if m.get("model") not in models: return None if m.get("model") not in ("<synthetic>", None) else out or None
            if m.get("id") in by_id: by_id[m["id"]]["blocks"] += blocks; continue
            by_id[m.get("id")] = msg = dict(role="assistant", blocks=blocks); out.append(msg)
        else: out.append(dict(role="user", blocks=blocks))
    return out


def text_of(content):
    if isinstance(content, str): return content
    return "\n".join(b.get("text") or "" for b in content or [] if isinstance(b, dict) and b.get("type") == "text")


def shorten(s, n):
    return s if len(s) <= n else s[:n * 2 // 3] + "\n[...]\n" + s[-n // 3:]


def to_chat(msgs, tool_chars, user_chars):
    chat = []
    for m in msgs:
        if m["role"] == "assistant":
            a = dict(role="assistant", content="".join(b.get("text") or "" for b in m["blocks"] if b.get("type") == "text"),
                     reasoning_content="".join(b.get("thinking") or "" for b in m["blocks"] if b.get("type") == "thinking"))
            calls = [dict(id=b.get("id"), type="function", function=dict(name=b.get("name") or "tool", arguments=json.dumps(b.get("input") or {}, ensure_ascii=False)))
                     for b in m["blocks"] if b.get("type") == "tool_use"]
            if calls: a["tool_calls"] = calls
            if a["content"] or a["reasoning_content"] or calls: chat.append(a)
            continue
        said = []
        for b in m["blocks"]:
            if b.get("type") == "tool_result": chat.append(dict(role="tool", tool_call_id=b.get("tool_use_id"), content=shorten(text_of(b.get("content")), tool_chars)))
            elif b.get("type") == "text": said.append(b.get("text") or "")
        if said: chat.append(dict(role="user", content=shorten("\n".join(said), user_chars)))
    return chat


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True); ap.add_argument("--tokens", type=int, default=500000, help="tokens the model wrote, in the training set")
    ap.add_argument("--model", action="append"); ap.add_argument("--from", dest="src", default=os.path.expanduser("~/.quetza/projects"))
    ap.add_argument("--tokenizer", required=True); ap.add_argument("--length", type=int, default=6144); ap.add_argument("--per-session", type=int, default=24000)
    ap.add_argument("--tool-chars", type=int, default=900); ap.add_argument("--user-chars", type=int, default=3000); ap.add_argument("--test-share", type=float, default=0.08)
    a = ap.parse_args(); models = set(a.model or ["deepseek-flash", "DeepSeek-V4.1-Flash-1214-XQ-EXL3-Xolotl"])
    from tokenizers import Tokenizer
    from serve.models import deepseek41_encoding as enc
    tok = Tokenizer.from_file(a.tokenizer); files = sorted(glob.glob(a.src + "/**/*.jsonl", recursive=True)); random.Random(7).shuffle(files)
    sets = {k: dict(tokens=[], loss=[], start=[], wrote=0, sessions=0) for k in ("train", "test")}; why = collections.Counter(); seen = set()
    goal = dict(train=a.tokens, test=int(a.tokens * a.test_share)); begin, end = tok.token_to_id(enc.ASSISTANT_SP_TOKEN), tok.token_to_id(enc.eos_token)
    if begin is None or end is None: sys.exit("the tokenizer lacks the chat tokens")
    for f in files:
        name = "test" if int(hashlib.sha1(os.path.basename(f).encode()).hexdigest(), 16) % 1000 < a.test_share * 1000 else "train"; s = sets[name]
        if s["wrote"] >= goal[name]: why["enough"] += 1; continue
        msgs = messages_of(f, models)
        if not msgs: why["another model or empty"] += 1; continue
        chat = to_chat(msgs, a.tool_chars, a.user_chars)
        while chat and chat[0]["role"] != "user": chat.pop(0)
        if not any(m["role"] == "assistant" for m in chat): why["no answers"] += 1; continue
        chat[0] = dict(chat[0])
        try: text = enc.encode_messages([dict(role="system", content="")] + chat, thinking_mode="thinking", drop_thinking=False)
        except Exception as e: why["not encodable: " + type(e).__name__] += 1; continue
        ids = np.array(tok.encode(text, add_special_tokens=False).ids, np.int32); loss = np.zeros(len(ids), np.uint8); on = False
        for i, t in enumerate(ids):   # what follows an assistant mark, up to its end mark
            if on: loss[i] = 1
            if t == begin: on = True
            elif t == end: on = False
        used = 0; at = 0; bos = ids[:1]
        while at < len(ids) and used < a.per_session and s["wrote"] < goal[name]:
            piece, mark = ids[at:at + a.length], loss[at:at + a.length]; at += a.length
            if len(piece) < 512 or mark.mean() < 0.25: continue
            key = hashlib.sha1(piece[:256].tobytes()).digest()
            if key in seen: continue
            seen.add(key); s["start"].append(sum(map(len, s["tokens"])))
            if at > a.length: piece, mark = np.concatenate([bos, piece]), np.concatenate([[0], mark]).astype(np.uint8)
            s["tokens"].append(piece); s["loss"].append(mark); s["wrote"] += int(mark.sum()); used += int(mark.sum())
        s["sessions"] += 1
    os.makedirs(a.out, exist_ok=True)
    for name, s in sets.items():
        if not s["tokens"]: sys.exit(f"nothing for {name}")
        t = np.concatenate(s["tokens"]); np.savez(f"{a.out}/{name}.npz", tokens=t, loss=np.concatenate(s["loss"]), start=np.array(s["start"], np.int64))
        print(f"{name}: {len(t):,} tokens in {len(s['tokens'])} pieces of {s['sessions']} sessions, {s['wrote']:,} written by the model ({s['wrote'] / len(t):.0%})")
    print("left out:", dict(why))


if __name__ == "__main__": main()
