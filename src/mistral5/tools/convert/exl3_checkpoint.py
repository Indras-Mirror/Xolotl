"""The language model of a .basalt pack read from an EXL3 checkpoint (ExLlamaV3's safetensors, as in the
Qwen3.8-Flash-Next-exl3 and Qwen4-35B-A3B-exl3 repositories on Hugging Face), for tools/convert/convert.py --exl3.
The format is in exl3.py.

  experts          per expert [gate trellis | up trellis | down trellis | suh_g svh_g suh_u svh_u suh_d svh_d]:
                   the trellis words as stored, tiles reordered output-major (tile (kt, nt) of the checkpoint at
                   nt * k/16 + kt), so 16 output rows are one contiguous run; the six fp16 vectors unchanged
  experts.layout   v5: `layer gu_type d_type offset blob_bytes`, the types 160 + 2 K (K the bits per weight)

  dense, gguf      every other language-model tensor under checkpoint.CheckpointDense's names, order and forms:
                   an EXL3 matrix's weight computed in double and stored once as Q6_K or Q8_0, an EXL3 embedding
                   table as Q8_0, the rest as BF16, F32 or F16
  gguf             the n-gram table: when the checkpoint directory holds ngram_embedding.safetensors, its rows (an fp16
                   scale and a ring of 160 steps of K bits, 2 + 20 K bytes) byte for byte as per_layer_token_embd.weight,
                   type 180 + K, and the heads' biases as per_layer_token_embd.head_bias (F16); else BASE's table, as
                   stored

Every expert of a layer must share one bitrate, gate and up one bitrate, and every matrix the mul1 codebook with
fp16 suh / svh; anything else is refused.  Needs numpy.
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

import numpy as np

import checkpoint as C
import exl3 as X
import model_sections as S
import tiktoken_tokenizer as TT

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from model_file import COPY_CHUNK, Stream  # noqa: E402

TYPE_BASE = 160          # engine type id of an EXL3 mul1 matrix: TYPE_BASE + 2 K
ROLES = ("gate_proj", "up_proj", "down_proj")
PARTS = ("trellis", "suh", "svh", "mul1")
ITEMSIZE = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U64": 8, "U32": 4,
            "U16": 2, "U8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1}   # safetensors dtypes -> bytes per value
F16_MAX = 65504.0        # the largest finite fp16 value
EXPERT = re.compile(r"model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(\w+)\.(\w+)")


class Exl3Checkpoint(C.Checkpoint):
    """checkpoint.Checkpoint of an EXL3 directory: quant_method exl3, every model shard present, mul1 markers."""

    def __init__(self, d):
        super().__init__(d)
        q = self.config.get("quantization_config") or {}
        if q.get("quant_method") != "exl3":
            raise S.ConvertError(f"{self.dir / 'config.json'}: quantization_config.quant_method is "
                                 f"{q.get('quant_method')!r}, expected exl3")
        self.quant = q
        self._check_extents()
        n = int(re.fullmatch(r"model-\d+-of-(\d+)\.safetensors", self.shards[0].name).group(1))
        if n != len(self.shards):
            raise S.ConvertError(f"{self.dir}: {len(self.shards)} of {n} model shards")
        self._check_markers()

    def _check_extents(self):
        """Every tensor's byte range is exactly its shape's worth of values: the readers take counts from the shapes,
        so a short tensor would be read on into the one stored after it."""
        for k, (p, _, dt, shape, n) in self.t.items():
            size = ITEMSIZE.get(dt)
            if size is None:
                raise S.ConvertError(f"{k} in {p.name} is {dt}, a type this converter does not know the size of")
            want = size * int(np.prod(shape, dtype=np.int64))
            if n != want:
                raise S.ConvertError(f"{k} in {p.name} holds {n} bytes, but {dt} {shape} is {want}")

    def _check_markers(self):
        """Every `.mul1` is the int32 scalar holding X.MUL1_MULT, as ExLlamaV3's loader requires."""
        for p in self.shards:
            marks = sorted((v[1], k, v) for k, v in self.t.items() if k.endswith(".mul1") and v[0] == p)
            if not marks:
                continue
            with open(p, "rb") as f:
                for off, k, (_, _, dt, shape, n) in marks:
                    if dt != "I32" or shape or n != 4:
                        raise S.ConvertError(f"{k} is {dt} {shape}, expected an I32 scalar")
                    f.seek(off)
                    stored = int.from_bytes(f.read(4), "little")
                    if stored != X.MUL1_MULT:
                        raise S.ConvertError(f"{k} holds {stored:#x}, expected {X.MUL1_MULT:#x} (the mul1 codebook)")


def _expert_job(args):
    """Blobs of some experts of one layer: per expert nine (path, offset, shape) reads, role-major, then part-major."""
    out = []
    for ex in args:
        tr, vec = [], []
        for (tp, to, tshape), (up, uo, un), (vp, vo, vn) in ex:
            t = np.fromfile(tp, dtype="<u2", count=int(np.prod(tshape)), offset=to).reshape(tshape)
            tr.append(np.ascontiguousarray(t.transpose(1, 0, 2)).tobytes())
            for p, o, n in ((up, uo, un), (vp, vo, vn)):
                v = np.fromfile(p, dtype="<f2", count=n, offset=o)
                if not np.isfinite(v).all():
                    return f"a scale vector with a non-finite value at {p.name}+{o}"
                vec.append(v.tobytes())
        out += tr + vec
    return b"".join(out)


NGRAM_FILE = "ngram_embedding.safetensors"
NGRAM_TYPE_BASE = 180    # engine type id of an n-gram row of K bits per value: NGRAM_TYPE_BASE + K
NGRAM_HEADS = 16         # hash heads of the n-gram table (the engine's PLE_N_HEADS)
NGRAM_NAME = "per_layer_token_embd.weight"
NGRAM_BIAS_NAME = "per_layer_token_embd.head_bias"


class NgramTable:
    """The n-gram table of an EXL3 checkpoint (format exl3_ngram_trellis): shards of rows that follow one another in
    the file, copied as they are, and the per-head bias.  `kv` is the pack's GGUF metadata: its hash constants (head
    offsets and vocabulary sizes, layer multipliers) must equal the file's, and `rows` is the table's row count in BASE."""

    def __init__(self, path, kv: dict, rows: int):
        self.path = pathlib.Path(path)
        head, base = S.read_safetensors_header(self.path)
        for k, v in head.items():   # every tensor's byte range is its shape's worth of values
            if k == "__metadata__":
                continue
            size = ITEMSIZE.get(v.get("dtype"))
            if size is None:
                raise S.ConvertError(f"{k} in {self.path.name} is {v.get('dtype')}, a type this converter does not know the size of")
            a, b = v["data_offsets"]
            if b - a != size * int(np.prod(v["shape"], dtype=np.int64)):
                raise S.ConvertError(f"{k} in {self.path.name} holds {b - a} bytes, but {v['dtype']} {v['shape']} is "
                                     f"{size * int(np.prod(v['shape'], dtype=np.int64))}")
        md = head.get("__metadata__") or {}
        if (md.get("format"), md.get("codebook")) != ("exl3_ngram_trellis", "mul1"):
            raise S.ConvertError(f"{self.path}: not an exl3_ngram_trellis table of mul1 rows")
        if md.get("row_dim") != str(X.NGRAM_DIM):
            raise S.ConvertError(f"{self.path}: rows of {md.get('row_dim')} values, not {X.NGRAM_DIM}; "
                                 "--ngram-from-base takes the base pack's table instead")

        def one(suffix, dtype, shape):
            found = [(k, v) for k, v in head.items() if k.endswith(suffix)]
            if len(found) != 1 or found[0][1]["dtype"] != dtype or list(found[0][1]["shape"]) != shape:
                raise S.ConvertError(f"{self.path}: expected one {dtype} {shape} tensor *{suffix}")
            a, b = found[0][1]["data_offsets"]
            return found[0][0], np.fromfile(self.path, dtype={"I64": "<i8", "F16": "<f2"}[dtype],
                                            count=(b - a) // ITEMSIZE[dtype], offset=base + a)

        arch = kv.get("general.architecture", "")
        heads = NGRAM_HEADS
        pairs = {}
        for key in ("head_offsets", "head_vocab_sizes", "layer_multipliers"):
            if not kv.get(f"{arch}.ple.{key}"):
                raise S.ConvertError(f"the base pack's metadata has no {arch}.ple.{key}")
        for suffix, key, n in ((".head_offsets", "head_offsets", heads), (".head_vocab_sizes", "head_vocab_sizes", heads),
                               (".layer_multipliers", "layer_multipliers", len(kv.get(f"{arch}.ple.layer_multipliers", [])))):
            _, v = one(suffix, "I64", [n])
            pairs[key] = [int(x) for x in v]
            if pairs[key] != [int(x) for x in kv.get(f"{arch}.ple.{key}", [])]:
                raise S.ConvertError(f"{self.path}: {key} differs from the pack's {arch}.ple.{key}")
        name, bias = one(".head_bias", "F16", [heads, X.NGRAM_DIM])
        if pairs["head_offsets"] != [sum(pairs["head_vocab_sizes"][:h]) for h in range(heads)]:
            raise S.ConvertError(f"{self.path}: head_offsets are not the running sum of head_vocab_sizes")
        if not np.isfinite(bias).all():
            raise S.ConvertError(f"{self.path}: head_bias has a non-finite value")
        self.bias = bias.tobytes()
        self.bias_shape = [X.NGRAM_DIM, heads]   # GGUF order: the fast axis first
        stem = name[:-len(".head_bias")]
        shards = {}
        for k, v in head.items():
            m = re.fullmatch(re.escape(stem) + r"\.shard_(\d+)\.trellis", k)
            if m:
                shards[int(m.group(1))] = v
        if not shards or sorted(shards) != list(range(len(shards))):
            raise S.ConvertError(f"{self.path}: the shards of {stem} are not numbered 0 .. n - 1")
        words = shards[0]["shape"][1]
        try:
            self.k = X.ngram_bits(words)
        except X.Exl3Error as e:
            raise S.ConvertError(f"{self.path}: {e}") from None
        self.row_bytes = 2 * words
        self.rows = 0
        end = shards[0]["data_offsets"][0]
        for i in range(len(shards)):
            v = shards[i]
            a, b = v["data_offsets"]
            if v["dtype"] != "I16" or len(v["shape"]) != 2 or v["shape"][1] != words or a != end or b - a != v["shape"][0] * self.row_bytes:
                raise S.ConvertError(f"{self.path}: shard {i} is not int16 rows of {words} that follow shard {i - 1}")
            end = b
            self.rows += v["shape"][0]
        # the table may end in padding rows past the last head's vocabulary, as BASE's does
        if self.rows != rows or self.rows < sum(pairs["head_vocab_sizes"]):
            raise S.ConvertError(f"{self.path}: {self.rows} rows, the pack's table has {rows} and the heads' vocabularies "
                                 f"add up to {sum(pairs['head_vocab_sizes'])}")
        # the file's own record of its geometry, when it has one, is what was derived
        for key, got in (("K", self.k), ("rows", self.rows)):
            if key in md and str(md[key]) != str(got):
                raise S.ConvertError(f"{self.path}: its metadata says {key} = {md[key]}, its tensors make {got}")
        self.offset = base + shards[0]["data_offsets"][0]
        self.nbytes = self.rows * self.row_bytes
        self.type_id = NGRAM_TYPE_BASE + self.k
        self.type_name = f"EXL3R_{self.k}"

    def part(self) -> "Stream":
        """The rows as a stream of whole rows, each row's fp16 scale checked finite on the way (the copy reads them once)."""
        return Stream(self.nbytes, self._chunks())

    def _chunks(self, chunk: int = COPY_CHUNK):
        step = max(1, chunk // self.row_bytes) * self.row_bytes
        left, row = self.nbytes, 0
        with open(self.path, "rb") as f:
            f.seek(self.offset)
            while left > 0:
                b = f.read(min(step, left))
                if not b or len(b) % self.row_bytes:   # the file shrank after its header was checked
                    raise S.ConvertError(f"{self.path}: short read of the table")
                scales = np.frombuffer(b, dtype="<u2").reshape(-1, self.row_bytes // 2)[:, 0]
                bad = np.flatnonzero((scales & 0x7C00) == 0x7C00)
                if len(bad):
                    raise S.ConvertError(f"{self.path}: row {row + int(bad[0])} has a non-finite scale")
                row += len(b) // self.row_bytes
                left -= len(b)
                yield b


def ngram_source(ngram, ck_dir, base_name: str, base_type: str, from_base: bool = False) -> str:
    """Which n-gram table the pack gets, in words: the checkpoint's rows (`ngram`, an NgramTable) or BASE's table."""
    if ngram is not None:
        return f"n-gram table: {NGRAM_FILE} of the checkpoint, EXL3 rows of {ngram.k} bits per value ({ngram.rows} rows)"
    why = f"{NGRAM_FILE} is not used (--ngram-from-base)" if from_base else f"{ck_dir} has no {NGRAM_FILE}"
    return f"n-gram table: {base_name}'s {base_type} table; {why}"


def check_config(ck: Exl3Checkpoint, kv: dict) -> None:
    """The checkpoint's config.json must say what `kv`, the GGUF metadata of the base pack, says on every key that steers
    inference (routed experts per token, expert count, RoPE, head geometry, token ids; checkpoint.inference_kv): the pack
    takes `kv` whole, so a checkpoint that differs would be run with the base's values."""
    tc = ck.text
    scaling = [k for k in ("rope_scaling", "rope_parameters") if isinstance(tc.get(k), dict)
               and tc[k].get("rope_type", tc[k].get("type", "default")) not in ("default", None)]
    if scaling:
        raise S.ConvertError(f"{ck.dir / 'config.json'}: {scaling[0]} is {tc[scaling[0]]}; the base pack's metadata "
                             "has no RoPE scaling")
    try:
        want = C.inference_kv(ck)
    except (KeyError, TypeError, ValueError) as err:
        raise S.ConvertError(f"{ck.dir / 'config.json'}: cannot read the settings to check the base pack against: "
                             f"{err!r}") from None
    for k, v in want.items():
        if kv.get(k) != v:
            raise S.ConvertError(f"{k} is {v!r} in the checkpoint's config.json and {kv.get(k)!r} in the base pack; "
                                 "it is not a pack of this model")


def check_vocabulary(d, kv: dict) -> None:
    """The checkpoint's tokenizer (vocab.json, merges.txt, the added tokens of tokenizer_config.json) must be the one in
    `kv`, the GGUF metadata of the base pack whose tokenizer, drafter and vision sections the pack takes: the same
    token at every id of either (an id the checkpoint leaves unassigned is `[PADn]` or `<|reserved_token_n|>` in the
    base), the same merges when either has any (or, with tiktoken.model in `d`, the base's are every split of its entries,
    as tiktoken_tokenizer.merges lists them for a pack built from it), the same eos and padding ids, and the same bos id
    unless the base has none and no BOS is added."""
    d = pathlib.Path(d)
    tokens, merges = kv.get("tokenizer.ggml.tokens"), kv.get("tokenizer.ggml.merges")
    try:
        ids = {t: int(i) for t, i in json.loads((d / "vocab.json").read_text(encoding="utf-8")).items()}
        cfg = d / "tokenizer_config.json"
        tcfg = json.loads(cfg.read_text(encoding="utf-8")) if cfg.is_file() else {}
        for i, a in (tcfg.get("added_tokens_decoder") or {}).items():
            ids[a["content"]] = int(i)
        lines = (d / "merges.txt").read_text(encoding="utf-8").split("\n")
        gen = d / "generation_config.json"
        gen = json.loads(gen.read_text(encoding="utf-8")) if gen.is_file() else {}
        config = json.loads((d / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError, TypeError) as err:
        raise S.ConvertError(f"{d}: the tokenizer cannot be read to check the base pack against: {err}") from None
    if not tokens or any(i >= len(tokens) or tokens[i] != t for t, i in ids.items()):
        raise S.ConvertError("the base pack's vocabulary differs from the checkpoint's; it is not a pack of this model")
    have = set(ids.values())
    lost = [i for i, t in enumerate(tokens) if i not in have and t not in (f"[PAD{i}]", TT.reserved_name(i))]
    if lost:
        raise S.ConvertError(f"the base pack assigns token {tokens[lost[0]]!r} to id {lost[0]} ({len(lost)} ids in all), "
                             "which the checkpoint's tokenizer does not have; it is not a pack of this model")
    mine = [m for m in lines if m and not m.startswith("#version")]
    tk = d / "tiktoken.model"
    if (merges or []) != mine and not (tk.is_file() and merges == TT.merges(TT.read_ranks(tk))):
        raise S.ConvertError(f"the base pack has {len(merges or [])} merges, the checkpoint {len(mine)}, or they differ; "
                             "it is not a pack of this model")
    text = config.get("text_config", config)

    def token_id(key):
        v = tcfg.get(key)
        v = v.get("content") if isinstance(v, dict) else v
        return ids.get(v) if v else None

    bos = token_id("bos_token")
    if bos is None:
        bos = gen.get("bos_token_id", text.get("bos_token_id"))
    want = {"tokenizer.ggml.eos_token_id": token_id("eos_token"), "tokenizer.ggml.padding_token_id": token_id("pad_token"),
            "tokenizer.ggml.bos_token_id": bos, "tokenizer.ggml.add_bos_token": bool(tcfg.get("add_bos_token", False))}
    if kv.get("tokenizer.ggml.bos_token_id") is None and not want["tokenizer.ggml.add_bos_token"]:
        del want["tokenizer.ggml.bos_token_id"]   # a GGUF may carry no BOS id; with no BOS added it is never read
    for k, v in want.items():
        if kv.get(k) != v:
            raise S.ConvertError(f"{k} is {v!r} in the checkpoint's tokenizer and {kv.get(k)!r} in the base pack; "
                                 "it is not a pack of this model")


class Exl3Experts:
    """The `experts` section of an EXL3 checkpoint and its `experts.layout`."""

    def __init__(self, ck: Exl3Checkpoint):
        tc = ck.text
        self.n_layers, self.n_expert = int(tc["num_hidden_layers"]), int(tc["num_experts"])
        h, ff = int(tc["hidden_size"]), int(tc["moe_intermediate_size"])
        if h % 128 or ff % 128:
            raise S.ConvertError(f"expert widths {h} x {ff} are not whole 128-value Hadamard blocks")
        self.h, self.ff = h, ff
        dims = {"gate_proj": (h, ff), "up_proj": (h, ff), "down_proj": (ff, h)}   # inputs, outputs
        for k in ck.t:
            m = EXPERT.fullmatch(k)
            if k.startswith("model.language_model.layers.") and ".mlp.experts." in k and (
                    not m or int(m.group(1)) >= self.n_layers or int(m.group(2)) >= self.n_expert
                    or m.group(3) not in ROLES or m.group(4) not in PARTS):
                raise S.ConvertError(f"unexpected expert tensor {k} (the model has {self.n_layers} layers of "
                                     f"{self.n_expert} experts; only mul1 trellis, suh and svh are read)")
        self.entries, self.layout, self.k2 = [], [], []
        self.vec_bytes = 6 * (h + ff)
        offset = 0
        for l in range(self.n_layers):
            layer, k2s = [], None
            for e in range(self.n_expert):
                ex, got = [], []
                for r in ROLES:
                    p = f"model.language_model.layers.{l}.mlp.experts.{e}.{r}."
                    k, n = dims[r]
                    for part in PARTS:
                        if p + part not in ck.t:
                            raise S.ConvertError(f"the checkpoint has no {p}{part}" + (
                                " (only the mul1 codebook is read)" if part == "mul1" else ""))
                    tp, to, tdt, tshape, _ = ck.t[p + "trellis"]
                    if tdt != "I16" or len(tshape) != 3 or tshape[:2] != [k // 16, n // 16]:
                        raise S.ConvertError(f"{p}trellis is {tdt} {tshape}, expected I16 [{k // 16}, {n // 16}, 16 K]")
                    try:
                        got.append(X.k2_of_words(tshape[2]))
                    except X.Exl3Error as err:
                        raise S.ConvertError(f"{p}trellis: {err}") from None
                    vs = []
                    for part, n_v in (("suh", k), ("svh", n)):
                        vp, vo, vdt, vshape, _ = ck.t[p + part]
                        if vdt != "F16" or vshape != [n_v]:
                            raise S.ConvertError(f"{p}{part} is {vdt} {vshape}, expected F16 [{n_v}]")
                        vs.append((vp, vo, n_v))
                    ex.append(((tp, to, tshape), vs[0], vs[1]))
                if got[0] != got[1]:
                    raise S.ConvertError(f"layer {l} expert {e}: gate is {got[0] / 2} bpw and up {got[1] / 2}")
                if k2s is None:
                    k2s = (got[0], got[2])
                elif k2s != (got[0], got[2]):
                    raise S.ConvertError(f"layer {l}: expert {e} is {got[0] / 2} / {got[2] / 2} bpw (gate-up / down), "
                                         f"expert 0 {k2s[0] / 2} / {k2s[1] / 2}; one bitrate per layer is required")
                layer.append(ex)
            blob = 2 * (h * ff * k2s[0] // 16) + h * ff * k2s[1] // 16 + self.vec_bytes
            self.entries.append(layer)
            self.k2.append(k2s)
            self.layout.append((l, TYPE_BASE + k2s[0], TYPE_BASE + k2s[1], offset, blob))
            offset += blob * self.n_expert
        self.total = offset
        self._check_range()

    def _check_range(self):
        """Refuse a matrix whose weights could pass fp16's range (the GPU prefill rounds them to fp16).  With
        W = diag(suh) Hk inner Hn diag(svh) and Hk, Hn normalized 128-point Hadamard blocks, W[i, j] is
        suh[i] svh[j] times a sum of 128 x 128 terms of Hk[i, a] inner[a, b] Hn[b, j], each at most max|inner| / 128 in
        magnitude, so |W| <= max|codebook| max|suh| max|svh| 128 (the sum of squares gives the same: 128 max|inner|).
        Only the scale vectors are read, a matrix per expert at a time."""
        top = float(np.abs(X.mul1_table().astype(np.float32)).max())
        for l, layer in enumerate(self.entries):
            for r, role in enumerate(ROLES):
                bound = np.empty(len(layer))
                for e, ex in enumerate(layer):
                    _, (up, uo, un), (vp, vo, vn) = ex[r]
                    su, sv = (np.fromfile(p, dtype="<f2", count=n, offset=o) for p, o, n in ((up, uo, un), (vp, vo, vn)))
                    bound[e] = top * float(np.abs(su).max(initial=0)) * float(np.abs(sv).max(initial=0)) * X.HAD
                over = np.flatnonzero(bound > F16_MAX)
                if over.size:
                    raise S.ConvertError(f"layer {l} expert {over[0]} {role}: its weights can reach {bound[over[0]]:.6g} "
                                         f"(max |codebook| {top:g} x max |suh| x max |svh| x {X.HAD}), past fp16's "
                                         f"{F16_MAX:g}" + (f"; {over.size - 1} more matrices in layer {l} {role}"
                                                           if over.size > 1 else ""))

    def layout_text(self) -> bytes:
        head = ("# experts v5: layer gu_type d_type offset blob_bytes (n_expert %d, total %d); EXL3 mul1 experts, "
                "type 160 + 2 K, a blob ends in fp16 suh_g svh_g suh_u svh_u suh_d svh_d\n" % (self.n_expert, self.total))
        return (head + "".join("%d %d %d %d %d\n" % x for x in self.layout)).encode("utf-8")

    def jobs(self, group: int):
        for l in range(self.n_layers):
            for s in range(0, self.n_expert, group):
                yield self.entries[l][s:s + group]

    def chunks(self, pool, group: int = 32, depth: int = 32):
        for b in S.bounded_imap(pool, _expert_job, self.jobs(group), depth):
            if isinstance(b, str):
                raise S.ConvertError(b)
            yield b

    def bitrates(self) -> dict:
        """bits per weight -> layers, for the pack's metadata."""
        out = {}
        for l, (g, d) in enumerate(self.k2):
            out.setdefault(f"{g / 2:g}/{d / 2:g}", []).append(l)
        return out


# ------------------------------------------------------------------ every other language-model tensor
class DenseView:
    """An EXL3 checkpoint as checkpoint.CheckpointDense reads one: a linear layer stored as trellis / suh / svh is
    the tensor `<stem>.weight` of type EXL3 and shape [outputs, inputs], a token embedding stored as trellis / signs
    one of type EXL3ROWS; `parts[name]` holds what its values are read from."""

    def __init__(self, ck: Exl3Checkpoint):
        self.dir, self.config, self.text, self.shards = ck.dir, ck.config, ck.text, ck.shards
        self.t, self.order, self.parts = {}, [], {}
        for k in ck.order:
            if C.SKIP.match(k):
                continue
            stem, _, part = k.rpartition(".")
            if part in ("suh", "svh", "mul1", "signs"):
                continue
            if part == "trellis":
                tr = ck.t[k]
                if tr[2] != "I16":
                    raise S.ConvertError(f"{k} is {tr[2]}")
                name = stem + ".weight"
                if stem + ".signs" in ck.t:
                    sg = ck.t[stem + ".signs"]
                    if sg[2] != "F16" or len(sg[3]) != 2 or sg[3][1] != X.RING or len(tr[3]) != 2:
                        raise S.ConvertError(f"{stem}: an embedding of trellis {tr[3]} and signs {sg[2]} {sg[3]}")
                    try:
                        X.ring_bits(tr[3][1], sg[3][0])
                    except X.Exl3Error as err:
                        raise S.ConvertError(f"{k}: {err}") from None
                    self.t[name] = (tr[0], tr[1], "EXL3ROWS", [tr[3][0], sg[3][0] * X.RING], tr[4])
                    self.parts[name] = (tr, sg)
                else:
                    for q in ("suh", "svh", "mul1"):
                        if f"{stem}.{q}" not in ck.t:
                            raise S.ConvertError(f"the checkpoint has no {stem}.{q}" + (
                                " (only the mul1 codebook is read)" if q == "mul1" else ""))
                    su, sv = ck.t[stem + ".suh"], ck.t[stem + ".svh"]
                    try:
                        X.k2_of_words(tr[3][2] if len(tr[3]) == 3 else 0)
                    except X.Exl3Error as err:
                        raise S.ConvertError(f"{k}: {err}") from None
                    k_in, n_out = tr[3][0] * 16, tr[3][1] * 16
                    if su[2] != "F16" or sv[2] != "F16" or su[3] != [k_in] or sv[3] != [n_out] or k_in % 128 or n_out % 128:
                        raise S.ConvertError(f"{stem}: trellis {tr[3]} with suh {su[2]} {su[3]} and svh {sv[2]} {sv[3]}")
                    self.t[name] = (tr[0], tr[1], "EXL3", [n_out, k_in], tr[4])
                    self.parts[name] = (tr, su, sv)
                self.order.append(name)
            else:
                self.t[k] = ck.t[k]
                self.order.append(k)

    def values(self, name) -> np.ndarray:
        p, off, dt, shape, n = self.t[name]
        if dt == "EXL3":
            return _exl3_rows(self.parts[name], 0, shape[0])
        if dt == "EXL3ROWS":
            raise S.ConvertError(f"{name}: an embedding table is read in chunks")
        raw = np.fromfile(p, dtype=np.uint8, count=n, offset=off)
        if dt == "BF16":
            return S._bf16_to_f32(raw.view("<u2")).reshape(shape)
        if dt == "F16":
            return raw.view("<f2").astype(np.float32).reshape(shape)
        if dt == "F32":
            return raw.view("<f4").reshape(shape)
        raise S.ConvertError(f"{name} is {dt}")


def _exl3_rows(parts, out0: int, n_out: int) -> np.ndarray:
    """Outputs [out0, out0 + n_out) (whole 128-output blocks) of an EXL3 matrix as float32 [n_out, inputs]."""
    (tp, to, _, tshape, _), (up, uo, _, ushape, _), (vp, vo, _, _, _) = parts
    tr = np.memmap(tp, dtype="<u2", mode="r", offset=to, shape=tuple(tshape))[:, out0 // 16:(out0 + n_out) // 16]
    suh = np.fromfile(up, dtype="<f2", count=ushape[0], offset=uo)
    svh = np.fromfile(vp, dtype="<f2", count=n_out, offset=vo + 2 * out0)
    w = X.weight(np.ascontiguousarray(tr), suh, svh)
    return np.ascontiguousarray(w.T, dtype=np.float32)


def _dense_job(args):
    """Rows of one tensor as Q6_K or Q8_0: a row range of an EXL3 matrix or embedding table, or a whole EXL3 matrix
    with its rows or columns in the GGUF order."""
    kind, parts, row0, rows, index, ty = args
    if kind == "rows":
        x = _exl3_rows(parts, row0, rows)
    elif kind == "table":
        (tp, to, _, tshape, _), (sp, so, _, sshape, _) = parts
        tr = np.memmap(tp, dtype="<u2", mode="r", offset=to, shape=tuple(tshape))[row0:row0 + rows]
        x = X.embedding_rows(tr, np.fromfile(sp, dtype="<f2", count=sshape[0] * sshape[1], offset=so).reshape(sshape))
    elif kind == "plain":   # a tensor stored as F16 or F32
        path, off, dt, ne0, ne1 = parts
        x = np.memmap(path, dtype="<f2" if dt == "F16" else "<f4", mode="r", offset=off, shape=(ne1, ne0))[row0:row0 + rows]
        x = x.astype(np.float32)
    else:
        x = _exl3_rows(parts, 0, rows)
        x = x[index] if kind == "all_rows" else x[:, index]
    if not np.isfinite(x).all():
        return "a non-finite value"
    x = np.ascontiguousarray(x).reshape(-1)
    return S.q6_k(x) if ty == "Q6_K" else S.q8_0(x)


class Exl3Dense(C.CheckpointDense):
    """checkpoint.CheckpointDense over an EXL3 checkpoint: the same GGUF names, order and forms.  A projection is its
    EXL3 weight W = diag(suh) H inner H diag(svh) computed in double and stored once, as Q6_K where its rows are whole
    256-value blocks and it has at most 6 bits per weight (unless `q6k` is false), Q8_0 elsewhere; a tensor the
    engine reads as BF16 is rounded to it (`rounded` counts the values that were not BF16 already)."""

    Q8_FROM_BITS = 6   # a matrix stored with more bits per weight than this is Q8_0 (Q6_K is coarser than the source)

    def __init__(self, ck: Exl3Checkpoint, q6k: bool = True):
        self.rounded = {}
        super().__init__(DenseView(ck), q6k=q6k)
        self._check_sources()

    def _check_sources(self):
        """Refuse before anything is written a tensor this converter cannot read: a float tensor of a type other than
        BF16, F16 or F32, or a quantized tensor that is stored plain and is not read as it is."""
        for name, t in self.tensors.items():
            dt = self.ck.t[t.src][2]
            if dt not in ("EXL3", "EXL3ROWS", "BF16", "F16", "F32"):
                raise S.ConvertError(f"{t.src} is {dt}; only EXL3 matrices and BF16, F16 or F32 tensors are read")
            if dt in ("F16", "F32") and t.type_name in ("Q8_0", "Q6_K") and t.how != "id":
                raise S.ConvertError(f"{t.src} is {dt} and would be {t.type_name} in the order of the transform {t.how}; "
                                     "only EXL3 matrices and BF16 tensors are reordered")

    def _source(self, name, dt, shape, f32=False):
        return None, dt.lower()   # DenseView's types; DenseView.values refuses any other

    def _mat_type(self, key, ne) -> str:
        src = self.ck.parts.get(key)
        if src is not None and len(src) == 3 and X.k2_of_words(src[0][3][2]) > 2 * self.Q8_FROM_BITS:
            return "Q8_0"
        return super()._mat_type(key, ne)

    def bytes(self, name) -> np.ndarray:
        t = self.tensors[name]
        if t.type_name != "BF16":
            return super().bytes(name)
        x = self.values(name)
        if not np.isfinite(x).all():
            raise S.ConvertError(f"{name} has a non-finite value")
        u = x.view(np.uint32)
        inexact = int(np.count_nonzero(u & 0xFFFF))
        if inexact:
            self.rounded[name] = inexact
        out = ((u.astype(np.uint64) + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")   # nearest, ties to even
        return np.frombuffer(out.tobytes(), dtype=np.uint8)

    def jobs(self, name):
        t = self.tensors[name]
        dt = self.ck.t[t.src][2]
        if dt == "BF16":
            yield from super().jobs(name)
            return
        ne0, ne1 = t.ne
        if dt in ("F16", "F32"):   # stored plain, quantized from its float rows as BF16 is
            p, off = self.ck.t[t.src][:2]
            step = max(1, C.VALUES_PER_JOB // ne0)
            for r in range(0, ne1, step):
                yield ("plain", (str(p), off, dt, ne0, ne1), r, min(step, ne1 - r), None, t.type_name)
            return
        parts = self.ck.parts[t.src]
        if dt == "EXL3ROWS":
            for r in range(0, ne1, 4096):
                yield ("table", parts, r, min(4096, ne1 - r), None, t.type_name)
        elif t.how == "id":
            step = max(128, C.VALUES_PER_JOB // ne0 // 128 * 128)
            for r in range(0, ne1, step):
                yield ("rows", parts, r, min(step, ne1 - r), None, t.type_name)
        elif t.how in ("vrows", "zrows"):   # the checkpoint's own GDN heads, as values() reorders a BF16 tensor
            yield ("all_rows", parts, 0, ne1, C._index(t.how, ne1, self.gdn_first, self.gdn[1], self.gdn[0], self.gdn[2]), t.type_name)
        elif t.how == "vcols":
            yield ("all_cols", parts, 0, ne1, C._index(t.how, ne0, 0, self.gdn[1], self.gdn[0], self.gdn[2]), t.type_name)
        else:
            raise S.ConvertError(f"{name}: no {t.type_name} path for the transform {t.how}")

    def chunks(self, name, pool, depth: int = 64):
        t = self.tensors[name]
        if self.ck.t[t.src][2] == "BF16":
            yield from super().chunks(name, pool, depth)
            return
        for b in S.bounded_imap(pool, _dense_job, self.jobs(name), depth):
            if isinstance(b, str):
                raise S.ConvertError(f"{name}: {b}")
            yield b

    def source_types(self) -> dict:
        """stored type <- source type -> count, for the pack's metadata."""
        out = {}
        for t in self.tensors.values():
            dt = self.ck.t[t.src][2]
            if dt == "EXL3":
                dt = "EXL3 %g bpw" % (X.k2_of_words(self.ck.parts[t.src][0][3][2]) / 2)
            elif dt == "EXL3ROWS":
                tr, sg = self.ck.parts[t.src]
                dt = "EXL3 rows %d bpw" % X.ring_bits(tr[3][1], sg[3][0])
            key = f"{t.type_name} <- {dt}"
            out[key] = out.get(key, 0) + 1
        return out
