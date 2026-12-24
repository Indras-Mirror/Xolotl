"""What the engine wrote with XOLOTL_PROMPT_RECORD=<dir> (src/ada/src/models/deepseek41/prompt_record.hpp): a file per prompt chunk, joined
to whole prompts and matched with the text set, which knows the tokens the model wrote."""
import struct
from pathlib import Path
import numpy as np

HEAD = struct.Struct("<8s6iq")


class Chunk:
    def __init__(self, path):
        self.path = Path(path)
        with open(path, "rb") as f: magic, self.T, self.n, self.nf, self.layers, self.k, _, self.pos0 = HEAD.unpack(f.read(HEAD.size))
        if magic != b"XOLPREC1": raise ValueError(f"{path}: not a prompt record")
        T, raw = self.T, np.memmap(path, np.uint8, "r")      # one map a file: a recording has hundreds of them
        def part(at, shape, kind): n = int(np.prod(shape)) * np.dtype(kind).itemsize; return raw[at:at + n].view(kind).reshape(shape), at + n
        self.tokens, at = part(HEAD.size, (T,), np.int32); self.state, at = part(at, (self.nf + 1, T, self.n), np.uint16); self.experts, _ = part(at, (self.layers, T, self.k), np.int16)   # state, bf16: the features, then the last state


class Prompt:
    """A whole prompt: tokens [T], loss [T], and rows of its chunks."""
    def __init__(self, chunks): self.chunks = chunks; self.tokens = np.concatenate([c.tokens for c in chunks]); self.first = chunks[0].pos0; self.loss = None
    def state(self, i): return np.concatenate([c.state[i] for c in self.chunks])
    def experts(self): return np.concatenate([c.experts for c in self.chunks], 1)


def prompts(folder):
    out, run = [], []
    for p in sorted(Path(folder).glob("*.rec")):
        c = Chunk(p)
        if run and c.pos0 == run[-1].pos0 + run[-1].T: run.append(c); continue
        if run: out.append(Prompt(run))
        run = [c]
    return out + ([Prompt(run)] if run else [])


def pieces(npz):
    d = np.load(npz); ends = np.append(d["start"][1:], len(d["tokens"])); return [(d["tokens"][a:b], d["loss"][a:b]) for a, b in zip(d["start"], ends)]


def marked(folder, npz):
    """The recorded prompts whose tokens are a piece's (a tokenizer may join a cut end differently: such a piece is left out)."""
    known = {t[:64].tobytes(): (t, l) for t, l in pieces(npz)}; known.update({t[1:65].tobytes(): (t[1:], l[1:]) for t, l in pieces(npz)}); out, bad = [], 0
    for p in prompts(folder):
        t, l = known.get(p.tokens[:64].tobytes(), (None, None)); n = 0 if t is None else min(len(t), len(p.tokens)); same = n and np.array_equal(t[:n], p.tokens[:n])
        if not same: bad += 1; continue
        p.loss = np.zeros(len(p.tokens), np.uint8); p.loss[:n] = l[:n]; p.key = p.tokens[:64].tobytes(); out.append(p)
    return out, bad


def piece_kinds(npz):
    """First tokens of a piece -> its kind of text, when the set says so."""
    d = np.load(npz); return {t[k:k + 64].tobytes(): str(n) for (t, _), n in zip(pieces(npz), d["kind"]) for k in (0, 1)} if "kind" in d else {}


def anchors(p, block=5):
    """Positions whose next `block` tokens the model wrote; the state of each of them is known."""
    ok = np.lib.stride_tricks.sliding_window_view(p.loss[1:], block).all(1); return np.nonzero(ok)[0][16:]   # some window to read
