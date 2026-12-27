"""point_server.py - "where on this picture is ...?" on Xolotl, without torch: a picture and instructions in, one box for each out.

  POST http://127.0.0.1:8766/point  {"png": base64 | "path": file, "do": ["Click the Paid box in the Moreau row", ...]}
       -> {"hits": [{"x", "y", "w", "h", "p"}, ...], "s": seconds}     pixels of the picture sent; p = share of the score in and right beside the winning cell
  POST /sky {"png" | "path"}  ->  {"nx", "ny", "dim", "rows": base64 float16 [ny * nx][dim]}     with --sky: what Sky-JEPA sees, one row per 16 px

Text half: xolotl-pointer (the dense engine) with the first layers of Dexter-1 0.8B and our trained weights; picture: strata-vision; the small head: numpy.
The whole picture is read, 32 px a token, up to --max-tokens.  trained_checkpoint.py makes the files.  This machine only.  docs/POINTER.md"""
import argparse, base64, http.server, io, json, math, os, sys, tempfile, threading, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pointer_model import Child, ln          # first: it sets numpy's thread count
import numpy as np
from PIL import Image
CELL, MAGIC = 32, 0x31545058


def cells(w, h, most):
    gw, gh = max(2, round(w / CELL)), max(2, round(h / CELL)); s = min(1, math.sqrt(most / (gw * gh))); return max(2, int(gw * s)), max(2, int(gh * s))


class PointModel:
    def __init__(self, folder, engine, vision, most=9600, gpu=True, gguf="pointer-Q8_0.gguf", mmproj="mmproj-Q8_0.gguf", sky=None, sky_engine=None):
        from safetensors.numpy import load_file
        from tokenizers import Tokenizer
        f = lambda n: os.path.join(folder, n); self.w = load_file(f("head.safetensors")); self.E = self.w["n.weight"].shape[0]; self.most = most; self.ms = {}
        self.dir = tempfile.TemporaryDirectory(prefix="xpoint-", dir="/dev/shm" if os.path.isdir("/dev/shm") else None); tok = Tokenizer.from_file(f("tokenizer.json")); self.ids = lambda t: tok.encode(t, add_special_tokens=False).ids
        self.a, self.b, self.c = map(self.ids, ("<|im_start|>user\n", "<|vision_start|>", "<|vision_end|><|im_end|>\n<|im_start|>assistant\n"))
        self.vis = Child([vision, "--mmproj", f(mmproj), "--model", f(gguf), "--max-tokens", str(most)] + (["--gpu"] if gpu else [])); self.eng = Child([engine, "--native", f(gguf), "--context", str(most + 512)])
        self.sky = Child([sky_engine, "--model", sky] + (["--gpu"] if gpu else [])) if sky else None

    def close(self): self.vis.close(); self.eng.close(); self.sky and self.sky.close(); self.dir.cleanup()

    def lin(self, n, x): return x @ self.w[n + ".weight"].T + self.w[n + ".bias"]

    def norm(self, n, x): return ln(x) * self.w[n + ".weight"] + self.w[n + ".bias"]

    def see(self, im):                       # -> the picture's rows, its grid, its own size
        im = im.convert("RGB"); wh = im.size; gw, gh = cells(*wh, self.most); d = self.dir.name
        if (gw * CELL, gh * CELL) != wh: im = im.resize((gw * CELL, gh * CELL), Image.BICUBIC)
        with open(d + "/p.ppm", "wb") as f: f.write(b"P6\n%d %d\n255\n" % im.size); f.write(im.tobytes())
        self.vis.ask(f"ENC {d}/p.ppm {d}/v"); r = np.fromfile(d + "/v", np.float32, offset=20).reshape(-1, self.E)
        if len(r) != gw * gh: raise RuntimeError(f"{len(r)} picture rows for a grid of {gw} x {gh}")
        return r, gw, gh, wh

    def look(self, im):                      # Sky-JEPA: the picture at its own size -> rows, nx, ny
        if not self.sky: raise ValueError("started without --sky")
        im = im.convert("RGB"); d = self.dir.name
        with open(d + "/s.ppm", "wb") as f: f.write(b"P6\n%d %d\n255\n" % im.size); f.write(im.tobytes())
        n, nx, ny, _ = self.sky.ask(f"ENC {d}/s.ppm {d}/s"); return np.fromfile(d + "/s", np.float32, offset=20).reshape(int(n), -1), int(nx), int(ny)

    def think(self, rows, gw, gh, text):     # -> the hidden rows of the picture and of the last token
        t = self.a + self.ids(text + "\n") + self.b; k, m, z = len(t), len(rows), len(self.c); n = k + m + z; d = self.dir.name
        pos = np.empty((n, 3), np.int32); pos[:k] = np.arange(k)[:, None]; r, c = np.divmod(np.arange(m), gw); pos[k:k + m] = np.stack([np.full(m, k), k + r, k + c], 1); pos[k + m:] = k + max(gw, gh) + np.arange(z)[:, None]
        with open(d + "/in", "wb") as f: f.write(np.array([MAGIC, n, 0, self.E], np.int32).tobytes()); f.write(pos.tobytes()); f.write(np.array(t + [-1] * m + self.c, np.int32).tobytes()); f.write(rows.tobytes())
        self.eng.ask(f"STEP {d}/in {d}/out"); h = np.fromfile(d + "/out", np.float32).reshape(n, self.E); return h[k:k + m], h[-1]

    def read(self, h, q, gw, gh, wh):
        h = self.norm("n", h); s = self.lin("k", h) @ self.lin("q", self.norm("m", q)) / 16 + self.lin("o", h)[:, 0]; i = int(s.argmax()); r, c = divmod(i, gw)
        y = self.lin("b.0", h[i]); y = y * np.array([.5 * (1 + math.erf(v / math.sqrt(2))) for v in y], np.float32); b = self.lin("b.2", y); size = np.clip(np.exp(b[2:]), .2, 200)
        p = np.exp(s - s[i]); p = (p / p.sum()).reshape(gh, gw); self.scores = s
        return dict(x=round(float(c + .5 + b[0]) * wh[0] / gw, 1), y=round(float(r + .5 + b[1]) * wh[1] / gh, 1), w=round(float(size[0]) * wh[0] / gw, 1), h=round(float(size[1]) * wh[1] / gh, 1), p=round(float(p[max(0, r - 1):r + 2, max(0, c - 1):c + 2].sum()), 3))

    def point(self, im, do):
        t = [time.perf_counter()]; v, gw, gh, wh = self.see(im); t.append(time.perf_counter()); out = []; e = a = 0
        for text in do: u = time.perf_counter(); h, q = self.think(v, gw, gh, text); w = time.perf_counter(); out.append(self.read(h, q, gw, gh, wh)); e += w - u; a += time.perf_counter() - w
        self.ms = dict(picture=t[1] - t[0], text=e, answer=a, tokens=len(v)); return out


def handler(model, name, lock=threading.Lock()):
    class S(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def say(self, code, d): b = json.dumps(d).encode(); self.send_response(code); self.send_header("content-type", "application/json"); self.send_header("content-length", str(len(b))); self.end_headers(); self.wfile.write(b)
        def do_GET(self): self.say(200, {"status": "ok", "model": name})
        def do_POST(self):
            if self.path not in ("/point", "/sky"): return self.say(404, {"error": "POST /point or /sky"})
            try:
                q = json.loads(self.rfile.read(int(self.headers["content-length"]))); t = time.time(); src = io.BytesIO(base64.b64decode(q["png"])) if q.get("png") else q["path"]
                if self.path == "/sky":
                    with lock, Image.open(src) as im: r, nx, ny = model.look(im)
                    return self.say(200, {"nx": nx, "ny": ny, "dim": r.shape[1], "rows": base64.b64encode(r.astype(np.float16).tobytes()).decode(), "s": round(time.time() - t, 3)})
                do = q["do"] if isinstance(q["do"], list) else [q["do"]]
                with lock, Image.open(src) as im: r = model.point(im, do); ms = {k: round(v * 1000) if k != "tokens" else v for k, v in model.ms.items()}
                self.say(200, {"hits": r, "s": round(time.time() - t, 3), "ms": ms})
            except Exception as e: self.say(500, {"error": f"{type(e).__name__}: {e}"[:300]})
    return S


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0]); a = p.add_argument
    a("--model", required=True, help="folder with pointer-Q8_0.gguf, mmproj-Q8_0.gguf, head.safetensors, tokenizer.json"); a("--engine", required=True, help="xolotl-pointer"); a("--vision", required=True, help="strata-vision")
    a("--port", type=int, default=8766); a("--max-tokens", type=int, default=9600, help="a bigger picture is scaled down to this many 32 px cells"); a("--vision-cpu", action="store_true")
    a("--sky", help="Sky-JEPA's file (sky_checkpoint.py): POST /sky"); a("--sky-engine", help="xolotl-sky"); o = p.parse_args()
    if o.sky and not o.sky_engine: p.error("--sky needs --sky-engine")
    m = PointModel(o.model, o.engine, o.vision, o.max_tokens, not o.vision_cpu, sky=o.sky, sky_engine=o.sky_engine)
    try: m.point(Image.new("RGB", (640, 480)), ["Click the Save button"]); print("ready", flush=True); http.server.ThreadingHTTPServer(("127.0.0.1", o.port), handler(m, o.model)).serve_forever()
    finally: m.close()


if __name__ == "__main__": main()
