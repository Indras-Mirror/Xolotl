#!/usr/bin/env python3
"""gen_traces.py PORT MODEL OUT.jsonl [N] - on-policy reasoning traces for the WSP capture (Concept Country recipe:
T=1.0, top-p 0.95, top-k 20, 4k cap). Appends; skips problems already in OUT (restartable)."""
import json, sys, time, urllib.request, os
port, model, out = sys.argv[1], sys.argv[2], sys.argv[3]
N = int(sys.argv[4]) if len(sys.argv) > 4 else 10**9
D = os.path.dirname(os.path.abspath(__file__))
probs = [json.loads(l) for l in open(f"{D}/problems.jsonl")][:N]
done = set()
if os.path.exists(out):
    done = {json.loads(l)["id"] for l in open(out)}
f = open(out, "a")
SAMPLES = int(os.environ.get("SAMPLES", 1))
probs = [dict(p, id=f"{p['id']}#{k}" if SAMPLES > 1 else p["id"]) for k in range(SAMPLES) for p in probs]
for i, p in enumerate(probs):
    if p["id"] in done: continue
    body = {"model": model, "messages": [{"role": "user", "content": p["q"] + "\n\nPut the final answer in \\boxed{}."}],
            "max_tokens": int(os.environ.get("CAP", 4096)), "temperature": 1.0, "top_p": 0.95, "top_k": 20, "stream": False}
    t0 = time.time()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": "Bearer x"})
    try:
        r = json.load(urllib.request.urlopen(req, timeout=3600))
    except Exception as e:
        print(f"#{i} ERROR {e}", flush=True); continue
    m = r["choices"][0]["message"]
    rec = dict(id=p["id"], q=p["q"], a=p["a"], reasoning=m.get("reasoning_content") or m.get("reasoning") or "",
               content=m.get("content") or "", finish=r["choices"][0].get("finish_reason"),
               tokens=(r.get("usage") or {}).get("completion_tokens"), wall=round(time.time() - t0, 1))
    f.write(json.dumps(rec) + "\n"); f.flush()
    print(f"#{i} {rec['finish']} tok={rec['tokens']} {rec['wall']}s", flush=True)
