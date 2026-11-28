#!/usr/bin/env python3
"""Compare an OpenAI /v1/embeddings server against the f32 reference: cos per text (+ token counts when the
server supports /tokenize). Usage: cmp_server.py MODEL_DIR URL [texts.jsonl|-]"""
import json, sys, time, urllib.request, torch
sys.path.insert(0, __import__('os').path.dirname(__file__))
from nomic_ref import NomicRef
def post(url, body):
    r = urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"}))
    return json.loads(r.read())
DEFAULT = ["search_query: rust async runtime comparison",
           "search_document: Tokio is an asynchronous runtime for Rust. It provides the building blocks needed for writing network applications.",
           "search_query: café naïve résumé 日本語 emoji 🚀 C++ std::vector<int>",
           "search_query: how does speculative decoding acceptance rate work",
           "search_document: " + "The quick brown fox jumps over the lazy dog. " * 40]
if __name__ == "__main__":
    torch.set_num_threads(2)
    d, url = sys.argv[1], sys.argv[2]
    texts = [json.loads(l)["text"] for l in open(sys.argv[3])] if len(sys.argv) > 3 else DEFAULT
    ref = NomicRef(d)
    cs = []
    for t in texts:
        e = torch.tensor(post(url, {"input": t})["data"][0]["embedding"]); e = e / e.norm()
        r = ref.embed([t])[0]
        cs.append(float((e * r).sum()))
    cs_s = sorted(cs)
    print(f"n={len(cs)} cos mean {sum(cs)/len(cs):.6f} min {cs_s[0]:.6f} p10 {cs_s[len(cs)//10]:.6f}")
    if len(cs) <= 10: print([round(c, 6) for c in cs])
