"""pointer_model.py - Dexter-1 0.8B (Steelman Labs, Apache-2.0) on Xolotl, without torch: one mouse step from the instruction, the screen now and 200 ms
ago, a zoomed crop round the cursor and the last 60 mouse states.  Text half: xolotl-pointer (the dense engine); pictures: strata-vision.
Layout, readout and gestures follow dexter_model/{prefix,policy,episode}.py; checked against it (docs/POINTER.md)."""
import atexit, collections, io, math, os, subprocess, tempfile, threading, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")   # before numpy: one thread per core made the readout 12 ms, up to 120 on a busy PC, instead of 4
import numpy as np
from PIL import Image

VSTART, VEND, FACTOR, MIN_PX, MAX_PX, CROP, RENDER = 248053, 248054, 32, 65536, 518400, 224, 672
MEAN, SCALE = np.array([650.0169387569567, 382.25309131441554], np.float32), np.float32(296.3851072094528)
ROWS, OFFSET, HISTORY, STRIDE_MS, HZ, HOLD_MS = 4, 2, 60, 200, 30, 50
TEXT, STATE, FOVEA, HEAD, FRAME = 0, 1, 2, 4, 5
UP, HOLD, CLICK, DOUBLE, RIGHT, SCROLL_UP, SCROLL_DOWN = range(7)


def smart_resize(height, width, factor=FACTOR, min_pixels=MIN_PX, max_pixels=MAX_PX):
    """Qwen2-VL's rule: both sides a multiple of `factor`, the area inside the limits, the shape kept as well as it goes."""
    if max(height, width) / min(height, width) > 200:
        raise ValueError("the picture is more than 200 times as long as it is wide")
    h, w = round(height / factor) * factor, round(width / factor) * factor
    if h * w > max_pixels:
        b = math.sqrt(height * width / max_pixels); h, w = max(factor, math.floor(height / b / factor) * factor), max(factor, math.floor(width / b / factor) * factor)
    elif h * w < min_pixels:
        b = math.sqrt(min_pixels / (height * width)); h, w = math.ceil(height * b / factor) * factor, math.ceil(width * b / factor) * factor
    return h, w


class Child:
    """A resident program that answers one line per line."""
    def __init__(self, argv, env=None, ready_s=120):
        self.lock = threading.Lock(); self.log = tempfile.TemporaryFile("w+")
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, env={**os.environ, **(env or {})})
        atexit.register(self.close); t = threading.Timer(ready_s, self.p.kill); t.start()
        try:
            for l in self.p.stdout:
                if l.startswith("READY"): return
                if l.startswith("ERR"): break
            else: l = "it ended"
            self.log.seek(0); raise RuntimeError(f"{os.path.basename(argv[0])}: {l.strip()} {self.log.read()[-300:]}")
        finally: t.cancel()

    def ask(self, line):
        with self.lock:
            self.p.stdin.write(line + "\n"); self.p.stdin.flush(); a = self.p.stdout.readline().strip()
        if not a.startswith("OK"): raise RuntimeError(a or "the program ended")
        return a.split()[1:]

    def close(self):
        if self.p.poll() is None: self.p.kill(); self.p.wait()


def ln(x, eps=1e-5):
    m = x.mean(-1, keepdims=True); return (x - m) / np.sqrt(((x - m) ** 2).mean(-1, keepdims=True) + eps)


def under(points, grid):                 # the (row, column) of the patch under each 0..1 point
    rows, cols = grid; p = np.floor(np.clip(points, 0, 1) * np.array([cols, rows], np.float32)).astype(np.int32); return np.minimum(p, [cols - 1, rows - 1])[:, ::-1]


class PointerModel:
    def __init__(self, folder, engine, vision, gguf="Dexter-1-0.8B-Q8_0.gguf", mmproj="mmproj-Dexter-1-0.8B-Q8_0.gguf", gpu=True):
        from safetensors.numpy import load_file
        from tokenizers import Tokenizer
        f = lambda n: os.path.join(folder, n); self.w = load_file(f("heads.safetensors")); self.tok = Tokenizer.from_file(f("tokenizer.json")); self.dir = tempfile.TemporaryDirectory(prefix="xpointer-", dir="/dev/shm" if os.path.isdir("/dev/shm") else None)
        self.vis = Child([vision, "--mmproj", f(mmproj), "--model", f(gguf), "--max-tokens", "1024"] + (["--gpu"] if gpu else []))
        self.eng = Child([engine, "--native", f(gguf)]); self.E = self.w["head_tokens.weight"].shape[1]
        self.seen, self.jpegs, self.stamps, self.ms = collections.OrderedDict(), collections.OrderedDict(), {}, {}

    def close(self): self.vis.close(); self.eng.close(); self.dir.cleanup()

    def lin(self, name, x): return x @ self.w[name + ".weight"].T + self.w[name + ".bias"]

    def ids(self, text): return self.tok.encode(text, add_special_tokens=False).ids

    @staticmethod
    def keep(cache, key, make, n=8):
        if key in cache: cache.move_to_end(key); return cache[key]
        v = cache[key] = make()
        while len(cache) > n: cache.popitem(last=False)
        return v

    def frame(self, jpeg):
        def read():
            im = Image.open(io.BytesIO(jpeg), formats=["JPEG"]).convert("RGB"); h, w = smart_resize(im.height, im.width)
            return np.asarray(im), np.asarray(im.resize((w, h), Image.BILINEAR))
        return self.keep(self.jpegs, jpeg, read)

    def rows(self, new, old=None):       # a picture (or a pair) -> its embedding rows; the last few are kept
        if old is not None and np.array_equal(old, new): old = None
        def enc():
            d = self.dir.name
            for n, a in (("a", old), ("b", new)):
                if a is not None:
                    with open(f"{d}/{n}.ppm", "wb") as f: f.write(b"P6\n%d %d\n255\n" % (a.shape[1], a.shape[0])); f.write(a.tobytes())
            self.vis.ask(f"PAIR {d}/a.ppm {d}/b.ppm {d}/v" if old is not None else f"ENC {d}/b.ppm {d}/v"); r = np.fromfile(d + "/v", np.float32, offset=20).reshape(-1, self.E)
            if len(r) != new.shape[0] * new.shape[1] // FACTOR ** 2: raise RuntimeError(f"{len(r)} picture rows for {new.shape[1]}x{new.shape[0]}")
            return r
        return self.keep(self.seen, (new.shape, new.tobytes(), None if old is None else old.tobytes()), enc, 4)

    def crop(self, full, cursor):        # 224 px round the cursor, kept inside the frame -> 672 px, and its box in 0..1
        h, w = full.shape[:2]; c = np.round(np.asarray(cursor, np.float32) * np.array([w, h], np.float32)).astype(int); slack = np.array([w - CROP, h - CROP])
        x, y = np.clip(c - CROP // 2, np.minimum(slack, 0), np.maximum(slack, 0)); out = np.zeros((CROP, CROP, 3), np.uint8); X, Y, X1, Y1 = max(x, 0), max(y, 0), min(x + CROP, w), min(y + CROP, h)
        out[Y - y:Y1 - y, X - x:X1 - x] = full[Y:Y1, X:X1]; return np.asarray(Image.fromarray(out).resize((RENDER, RENDER), Image.BILINEAR)), np.array([x / w, y / h, CROP / w, CROP / h], np.float32)

    def step(self, jpegs, states, times, task):
        """jpegs (200 ms ago, now), states [60][x, y, left, right, scroll] in 0..1, their times in s, the prompt -> actions [4][5], (x, y), status probabilities"""
        t0 = time.perf_counter(); st = np.asarray(states, np.float32); (_, old), (full, new) = map(self.frame, jpegs); H, W = full.shape[:2]; zoom, box = self.crop(full, st[-1, :2]); t1 = time.perf_counter()
        fr = self.rows(new, old if old.shape == new.shape else None); fv = self.rows(zoom); t2 = time.perf_counter()
        grid, zgrid = (new.shape[0] // FACTOR, new.shape[1] // FACTOR), (RENDER // FACTOR,) * 2
        proj = np.concatenate([(st[:, :2] * np.array([W, H], np.float32) - MEAN) / SCALE, 2 * st[:, 2:] - 1], 1); srow = self.lin("state_proj", proj).astype(np.float32)
        ids, seg, pos, given, ipos, isize = [], [], [], [], [], []; at = 0
        def text(t, s=TEXT):
            nonlocal at
            for i in t: ids.append(i); seg.append(s); pos.append((at,) * 3); ipos.append((0, 0)); isize.append((0, 0)); at += 1
        def picture(r, g, s, b, inside=None):
            nonlocal at
            yx = np.stack(np.meshgrid(np.arange(g[0]), np.arange(g[1]), indexing="ij"), -1).reshape(-1, 2); size = b[2:] / np.array([g[1], g[0]], np.float32); mid = b[:2] + (yx[:, ::-1].astype(np.float32) + np.float32(.5)) * size
            rc = yx if inside is None else under(mid, inside[1]); o = at if inside is None else inside[0]
            ids.extend([-1] * len(r)); seg.extend([s] * len(r)); pos.extend((o, o + int(a), o + int(c)) for a, c in rc); given.append(r); ipos.extend(map(tuple, mid)); isize.extend([tuple(size)] * len(r)); at += max(g)
        prompt = self.ids(task + "\n"); text(prompt); text([VSTART]); base = (at, grid); picture(fr, grid, FRAME, np.array([0, 0, 1, 1], np.float32)); text([VEND]); keep = len(ids)
        text([VSTART]); picture(fv, zgrid, FOVEA, box, base); text([VEND]); cell = under(st[:, :2], grid); rel = np.asarray(times, np.float32).astype(np.float64); rel = (rel - rel[-1]).astype(np.float32); rel = rel - rel[0]
        for i in range(len(st)):
            left = len(st) - 1 - i
            if left and (left - OFFSET) % ROWS == 0:
                s = f"<{rel[i]:.2f} seconds>"; text(self.stamps.get(s) or self.stamps.setdefault(s, self.ids(s)))
            ids.append(-1); seg.append(STATE); pos.append((base[0], base[0] + int(cell[i, 0]), base[0] + int(cell[i, 1]))); given.append(srow[i:i + 1]); ipos.append((0, 0)); isize.append((0, 0))
        text([-1] * 4, HEAD); given.append(self.w["head_tokens.weight"]); t3 = time.perf_counter()
        n, d = len(ids), self.dir.name
        with open(d + "/in", "wb") as f:
            f.write(np.array([0x31545058, n, keep, self.E], np.int32).tobytes()); f.write(np.array(pos, np.int32).tobytes()); f.write(np.array(ids, np.int32).tobytes()); f.write(np.concatenate(given).astype(np.float32).tobytes())
        _, reused, ems = self.eng.ask(f"STEP {d}/in {d}/out"); reused = int(reused); h = np.fromfile(d + "/out", np.float32).reshape(n - reused, self.E); t4 = time.perf_counter()
        xy, act, status = self.read(h, np.array(seg), np.array(ipos, np.float32), np.array(isize, np.float32), len(prompt), st[-1, 2] > .5, keep, reused); t5 = time.perf_counter()
        self.ms = dict(read=t1 - t0, pictures=t2 - t1, layout=t3 - t2, text=t4 - t3, answer=t5 - t4, reused=reused, rows=n); self.last = dict(ids=ids, pos=pos, seg=seg, hidden=h)
        return act, (float(xy[0]), float(xy[1])), tuple(float(x) for x in status)

    def read(self, h, seg, pos, size, prompt, held, keep=0, reused=0):
        """h: the hidden rows from row `reused` on; what the rows before it gave (keys of the frame, queries of the prompt) is kept from the step that read them"""
        act, stat = np.concatenate([h[-2], h[-1]]), np.concatenate([h[-4], h[-3]]); crop = seg == FOVEA; full = seg == FRAME; I = np.flatnonzero(crop | full); n = len(seg)
        key = lambda i: self.lin("pointer_head.key", np.concatenate([ln(h[i - reused]), pos[i]], 1)); early = I < keep
        if not reused: self.kept = self.lin("pointer_head.prompt_query", ln(h[:prompt])), key(I[early])
        q = np.concatenate([self.lin("pointer_head.query", ln(act))[None], self.kept[0]]); k = np.concatenate([self.kept[1], key(I[~early])])
        s = q @ k.T / np.sqrt(k.shape[1]); m = s.max(0); sc = np.full(n, -np.inf, np.float32); sc[I] = m + np.log(np.exp(s - m).sum(0))
        b = np.where(full, sc, -np.inf).argmax(); c, use = pos[b], full; near = crop & (np.abs(pos - c) <= 1.5 * size[b]).all(1)       # the frame says where, the crop refines
        if near.any() and ((c >= (pos - size / 2)[crop].min(0)) & (c < (pos + size / 2)[crop].max(0))).all(): use = near
        b = np.where(use, sc, -np.inf).argmax(); i = np.flatnonzero(use & (np.abs(pos - pos[b]) <= 1.5 * size[b]).all(1) & (size == size[b]).all(1)); p = np.exp(sc[i] - sc[i].max()); xy = np.clip((p[:, None] * pos[i]).sum(0) / p.sum(), 0, 1)
        g = self.lin("step_expert.projection", act); st = self.lin("task_status_head.projection", stat); st = np.exp(st - st.max()); self.scores = sc
        if held: g[[RIGHT, SCROLL_UP, SCROLL_DOWN]] = -np.inf
        g = self.gesture = int(g.argmax()); a = np.zeros((ROWS, 5), np.float32); a[:, :2] = xy
        if g == HOLD: a[:, 2] = 1
        elif g in (CLICK, DOUBLE) or g == UP and held: a[0, 2] = 1
        if g == DOUBLE: a[2, 2] = 1
        if g == RIGHT: a[0, 3] = 1
        a[0, 4] = {SCROLL_UP: 1, SCROLL_DOWN: -1}.get(g, 0); return xy, a, st / st.sum()
