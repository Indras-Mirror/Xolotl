"""The reference byte-level BPE tokenizer, read back from the model's `tokenizer/` directory.

The GGUF metadata carries the whole tokenizer (gpt2 model, tokens, merges, token types, `qwen35` pre-tokenizer,
chat template), so no weights are needed. Any byte maps to a printable character, so there is no UNK token, and
`decode(encode(s)) == s` is the check that catches byte-offset, merge-order and pre-tokenizer mistakes.
"""
from __future__ import annotations

import bisect
import json
import pathlib
import sys

import regex

# ------------------------------------------------------------------ byte <-> unicode (GPT-2 byte-level BPE)
def bytes_to_unicode() -> dict[int, str]:
    """The GPT-2 byte encoder: bytes 33..126, 161..172, 174..255 map to themselves, the other 68 are shifted to
    256+n in order; a wrong order is invisible in the ids."""
    bs = (list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


BYTE_TO_UNICODE = bytes_to_unicode()
UNICODE_TO_BYTE = {v: k for k, v in BYTE_TO_UNICODE.items()}

# The `qwen35` pre-tokenizer, transcribed from llama.cpp's LLAMA_VOCAB_PRE_TYPE_QWEN35. Unlike the QWEN3 pattern it
# keeps `\p{M}` in the letter class and out of the punctuation class; without that a combining mark is swallowed into
# the next punctuation run. Round trips cannot see the difference; only an oracle comparison can.
QWEN35_PATTERN = (
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# The `joyai-llm` pre-tokenizer (llama.cpp LLAMA_VOCAB_PRE_TYPE_JOYAI_LLM): the regexes apply in turn, each one
# splitting the pieces the previous left; text a regex does not match stays a piece for the next.
JOYAI_PATTERNS = [
    r"\p{N}{1,3}",
    "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+",
    r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+"
    r"| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
]
# `hy_v4` (Hy4-flash) is the same three regexes (LLAMA_VOCAB_PRE_TYPE_HY_V4 shares the JOYAI_LLM case).
# `ernie55` (ERNIE-5.5-Flash, tokenizer.json / src/models/ernie55/tokenizer/pretok_ernie55.cpp): right-aligned
# 3-digit runs, CJK/kana runs, then ERNIE 5.5's word/punctuation/whitespace regex.
ERNIE55_PATTERNS = [
    r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))",
    "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+",
    r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+"
    r"| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
]
# `inkling2` (Inkling 2): OpenAI's o200k split, the one regex of the checkpoint's tokenizer.json (llama.cpp maps it to
# LLAMA_VOCAB_PRE_TYPE_GPT4O).
INKLING2_PATTERNS = [
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+",
]
# `glm4` and `glm5` (GLM-4.6, GLM-5.x, whose GGUFs name either): ChatGLM 4's one regex, digit runs of up to three
# (llama.cpp LLAMA_VOCAB_PRE_TYPE_CHATGLM4, which it also gives `ignore_merges`). Transcribed as it stands, letter
# class `\p{L}` without the `\p{M}` of the qwen35 pattern.
GLM4_PATTERNS = [
    "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+",
]
# `mistral5` (Tekken v15, tekken.json's own pattern): the GPT-4o letter classes, digits in right-aligned runs of three,
# applied by tiktoken (a piece that is an entry is that token)
MISTRAL5_PATTERNS = [
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))"
    r"|\p{N}{1,2}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+",
]
PRE_PATTERNS = {"joyai-llm": JOYAI_PATTERNS, "ernie55": ERNIE55_PATTERNS, "mistral5": MISTRAL5_PATTERNS, "tekken": MISTRAL5_PATTERNS, "hy_v4": JOYAI_PATTERNS,
                "inkling2": INKLING2_PATTERNS, "gpt-4o": INKLING2_PATTERNS, "glm4": GLM4_PATTERNS, "glm5": GLM4_PATTERNS, "museglimmer": INKLING2_PATTERNS}
PRE_SOURCES = {"joyai-llm": "JOYAI_LLM", "mistral5": "TEKKEN", "tekken": "TEKKEN", "hy_v4": "HY_V4", "inkling2": "GPT4O",
               "gpt-4o": "GPT4O", "glm4": "CHATGLM4", "glm5": "CHATGLM4", "museglimmer": "GPT4O"}
# pre-tokenizers whose checkpoint sets Hugging Face BPE's ignore_merges: a piece that is a vocabulary entry is that token
# (llama.cpp sets ignore_merges for the same pre-types)
IGNORE_MERGES = {"inkling2", "gpt-4o", "glm4", "glm5", "qwen4", "mistral5", "tekken", "museglimmer"}   # qwen4: the qwen35 split, tiktoken-encoded
# SentencePiece-style BPE (its normalizer turns a space into U+2581, with byte fallback), as the engine's tokenizer runs it
# for these models: a span between special tokens is one piece; a piece starts from its characters, each a one-character
# entry or else its bytes' fallback tokens (<0xNN>, GGUF type 6), U+2581 read as a space; then the merges by rank
SENTENCEPIECE = {"gemma4"}
PRE_PATTERNS["gemma4"] = [r"(?s).+"]
TYPE_BYTE = 6


def _one_character(spelled: str) -> bool:
    """A token spelled in the byte alphabet that is one whole UTF-8 character."""
    if not spelled or any(c not in UNICODE_TO_BYTE for c in spelled):
        return False
    try:
        return len(bytes(UNICODE_TO_BYTE[c] for c in spelled).decode("utf-8")) == 1
    except UnicodeDecodeError:
        return False


class Tokenizer:
    def __init__(self, tokens: list[str], merges: list[str], token_types: list[int] | None = None,
                 pre: str = "qwen35", special_ids: dict[str, int] | None = None):
        self.tokens = tokens
        self.pre = pre
        self.token_types = token_types
        self.special_ids = special_ids or {}
        self.ids = {t: i for i, t in enumerate(tokens)}
        if len(self.ids) != len(tokens):
            raise ValueError("vocabulary has duplicate tokens: %d entries, %d unique"
                             % (len(tokens), len(self.ids)))
        # merges as (left, right) -> rank; a non-total order or an unknown token would silently change ids, so check
        self.ranks: dict[tuple[str, str], int] = {}
        for i, m in enumerate(merges):
            parts = m.split(" ")
            if len(parts) != 2:
                raise ValueError("merge %d is not a pair: %r" % (i, m))
            if parts[0] not in self.ids or parts[1] not in self.ids:
                raise ValueError("merge %d names a token outside the vocabulary: %r" % (i, m))
            self.ranks[(parts[0], parts[1])] = i
        self._res = [regex.compile(p) for p in PRE_PATTERNS.get(pre, [QWEN35_PATTERN])]
        self.ignore_merges = pre in IGNORE_MERGES
        self.sentencepiece = pre in SENTENCEPIECE
        if self.sentencepiece:
            types = token_types or []
            self.byte_tokens = {}    # byte -> its fallback token
            for i, ty in enumerate(types):
                if ty == TYPE_BYTE:
                    self.byte_tokens[int(tokens[i][3:5], 16)] = tokens[i]
            if len(self.byte_tokens) != 256:
                raise ValueError("a SentencePiece vocabulary needs a byte-fallback token for every byte")
            # the one-character entries a piece starts from (spelled in the byte alphabet, so one character's bytes)
            self.chars = {t for i, t in enumerate(tokens)
                          if (not types or types[i] not in (3, 4, TYPE_BYTE)) and _one_character(t)}

        # Literals matched directly instead of through BPE (GGUF token types):
        #   * type 4 (USER_DEFINED: `<think>`, `<tool_call>`, ...) always matches, with or without parse_special;
        #   * type 3 (CONTROL: `<|im_start|>`, `<|im_end|>`, ...) matches only when parse_special is set.
        # This mirrors llama.cpp; treating them alike changes chat prompts.
        self.special_tokens: dict[str, int] = {}
        if token_types:
            for i, ty in enumerate(token_types):
                if ty in (3, 4):
                    self.special_tokens[tokens[i]] = i
        always = [t for t, i in self.special_tokens.items() if token_types and token_types[i] == 4]
        # longest literal first so `<|im_end|>` cannot match a shorter prefix; regex.escape for metacharacters
        self._always_re = self._alt(always)
        self._special_re = self._alt(list(self.special_tokens))

    @staticmethod
    def _alt(literals: list[str]):
        if not literals:
            return None
        return regex.compile("|".join(regex.escape(s) for s in sorted(literals, key=len, reverse=True)))

    # -------------------------------------------------------------- constructors
    @classmethod
    def from_gguf(cls, path) -> "Tokenizer":
        return cls.from_metadata(_gguf_metadata(path))

    @classmethod
    def from_metadata(cls, md: dict) -> "Tokenizer":
        """From GGUF tokenizer metadata (`tokenizer.ggml.*`), as a GGUF file or a converter carries it."""
        need = ["tokenizer.ggml.tokens", "tokenizer.ggml.merges"]
        missing = [k for k in need if k not in md]
        if missing:
            raise ValueError("GGUF is missing %s; it does not carry a tokenizer" % ", ".join(missing))
        model = md.get("tokenizer.ggml.model")
        if model != "gpt2":
            raise ValueError("expected a byte-level BPE tokenizer (model 'gpt2'), got %r" % model)
        special = {k: int(md[k]) for k in md
                   if k.startswith("tokenizer.ggml.") and k.endswith("_token_id")}
        return cls(list(md["tokenizer.ggml.tokens"]), list(md["tokenizer.ggml.merges"]),
                   list(md.get("tokenizer.ggml.token_type") or []) or None,
                   md.get("tokenizer.ggml.pre", "qwen35"), special)

    # -------------------------------------------------------------- the algorithm
    def _bpe(self, word: str) -> list[str]:
        """Merge `word` (already byte-mapped) by lowest rank first, not left to right; long words go to _bpe_heap."""
        if len(word) > self.HEAP_MIN:
            return self._bpe_heap(word)
        ranks_get = self.ranks.get      # read once: the scan below works on a local, not on `self` per symbol pair
        parts = list(word)
        while len(parts) > 1:
            best, best_rank = None, None
            for i in range(len(parts) - 1):
                r = ranks_get((parts[i], parts[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = i, r
            if best is None:
                break
            parts[best:best + 2] = [parts[best] + parts[best + 1]]
        return parts

    HEAP_MIN = 64       # longer words use the heap

    def _bpe_heap(self, word: str) -> list[str]:
        """_bpe's result in O(n log n): a linked list of symbols and a heap of ranked pairs keyed (rank, position);
        stale pairs are skipped."""
        import heapq
        parts = list(word)
        n = len(parts)
        nxt = list(range(1, n)) + [-1]
        prv = list(range(-1, n - 1))
        ranks = self.ranks
        heap = []
        for i in range(n - 1):
            r = ranks.get((parts[i], parts[i + 1]))
            if r is not None:
                heap.append((r, i, parts[i], parts[i + 1]))
        heapq.heapify(heap)
        while heap:
            r, i, left, right = heapq.heappop(heap)
            j = nxt[i]
            if parts[i] != left or j < 0 or parts[j] != right:
                continue                                # stale: a symbol has merged since
            parts[i] = left + right
            parts[j] = None                             # j merged into i
            k = nxt[j]
            nxt[i] = k
            if k >= 0:
                prv[k] = i
                r2 = ranks.get((parts[i], parts[k]))
                if r2 is not None:
                    heapq.heappush(heap, (r2, i, parts[i], parts[k]))
            p = prv[i]
            if p >= 0:
                r2 = ranks.get((parts[p], parts[i]))
                if r2 is not None:
                    heapq.heappush(heap, (r2, p, parts[p], parts[i]))
        return [s for s in parts if s is not None]

    PIECE_CACHE_MAX = 200_000
    # Runs of letters or whitespace can span the request. Bound both the retained
    # string and its token list (at most four byte tokens per character).
    PIECE_CACHE_CHARS = 128

    def _split(self, text: str) -> list[str]:
        if len(self._res) == 1:
            return self._res[0].findall(text)
        pieces = [text]
        for rx in self._res:
            nxt = []
            for p in pieces:
                pos = 0
                for m in rx.finditer(p):
                    if m.start() > pos:
                        nxt.append(p[pos:m.start()])
                    if m.end() > m.start():
                        nxt.append(m.group(0))
                    pos = m.end()
                if pos < len(p):
                    nxt.append(p[pos:])
            pieces = nxt
        return pieces

    def _encode_plain(self, text: str) -> list[int]:
        out: list[int] = []
        # A piece's ids depend on the piece alone, so repeated pieces (most of a resent conversation) are looked up
        # instead of merged again. Same ids as running _bpe each time. Idea from Strata f346dc6 (MIT).
        cache = self.__dict__.setdefault("_piece_ids", {})
        for piece in self._split(text):
            got = cache.get(piece)
            if got is not None:
                out.extend(got)
                continue
            if self.sentencepiece:
                got = [self.ids[t] for t in self._bpe(self._spm_symbols(piece))]
            else:
                mapped = "".join(BYTE_TO_UNICODE[b] for b in piece.encode("utf-8"))
                got = []
                whole = self.ids.get(mapped) if self.ignore_merges else None
                if whole is not None and mapped not in self.special_tokens:
                    got.append(whole)
                for tok in self._bpe(mapped) if not got else ():
                    i = self.ids.get(tok)
                    if i is None:
                        raise KeyError("BPE produced a token outside the vocabulary: %r" % tok)
                    got.append(i)
            if len(piece) <= self.PIECE_CACHE_CHARS and len(cache) < self.PIECE_CACHE_MAX:
                cache[piece] = got
            out.extend(got)
        return out

    def _spm_symbols(self, piece: str) -> list[str]:
        out = []
        for ch in piece:
            raw = (" " if ch == "\u2581" else ch).encode("utf-8")
            spelled = "".join(BYTE_TO_UNICODE[b] for b in raw)
            if spelled in self.chars:
                out.append(spelled)
            else:
                out.extend(self.byte_tokens[b] for b in raw)
        return out

    def _encode_run(self, text: str, a: int, b: int, cuts: list[int]) -> list[int]:
        """`text[a:b]` BPE-d, pre-tokenized afresh at each of the sorted `cuts` inside it."""
        out: list[int] = []
        for c in cuts[bisect.bisect_right(cuts, a):bisect.bisect_left(cuts, b)]:
            out.extend(self._encode_plain(text[a:c]))
            a = c
        out.extend(self._encode_plain(text[a:b]))
        return out

    def _encode_matching(self, text: str, pat, plain=(), cuts=()) -> list[int]:
        """Encode `text`, emitting literal `pat` matches as single tokens and BPE-ing the rest. The split is on raw
        text; matches inside `plain` spans are left to the text around them; the text between two `cuts` is
        pre-tokenized on its own."""
        cuts = sorted(cuts)
        if pat is None:
            return self._encode_run(text, 0, len(text), cuts)
        spans: list[tuple[int, int]] = []
        if plain:
            for a, b in sorted((a, b) for a, b in plain if a < b):
                if spans and a <= spans[-1][1]:
                    if b > spans[-1][1]:
                        spans[-1] = (spans[-1][0], b)
                else:
                    spans.append((a, b))
        n_spans = len(spans)
        j = 0
        out: list[int] = []
        pos = 0
        for m in pat.finditer(text):
            start = m.start()
            if n_spans:
                while j < n_spans and spans[j][1] <= start:
                    j += 1
                if j < n_spans and spans[j][0] <= start:
                    continue
            if start > pos:
                out.extend(self._encode_run(text, pos, start, cuts))
            out.append(self.special_tokens[m.group(0)])
            pos = m.end()
        if pos < len(text):
            out.extend(self._encode_run(text, pos, len(text), cuts))
        return out

    def encode(self, text: str, parse_special: bool = False, plain=(), cuts=()) -> list[int]:
        """Tokenize `text`. `parse_special` governs only type-3 CONTROL literals; type-4 USER_DEFINED ones always match.
        `plain`: (start, end) spans that stay ordinary text even where they spell a literal. `cuts`: offsets where
        pre-tokenizing starts afresh, as if the text on each side were tokenized on its own (an encoder's segments)."""
        return self._encode_matching(text, self._special_re if parse_special else self._always_re, plain, cuts)

    def token_bytes(self, i: int) -> bytes:
        """The raw bytes of one token (a multi-byte character can be split across tokens)."""
        cache = self.__dict__.setdefault("_bytes_cache", {})
        b = cache.get(i)
        if b is None:
            if i < 0 or i >= len(self.tokens):
                raise IndexError("token id %d is outside the vocabulary (%d)" % (i, len(self.tokens)))
            if self.sentencepiece and self.token_types[i] == TYPE_BYTE:   # <0xNN>: that byte
                b = cache[i] = bytes([int(self.tokens[i][3:5], 16)])
                return b
            raw = bytearray()
            for ch in self.tokens[i]:
                v = UNICODE_TO_BYTE.get(ch)
                if v is None:
                    if self.special_tokens.get(self.tokens[i]) == i:    # a special's text is the literal itself
                        raw = bytearray(self.tokens[i].encode("utf-8"))
                        break
                    raise KeyError("token %d contains a character outside the byte alphabet: %r" % (i, ch))
                raw.append(v)
            b = cache[i] = bytes(raw)
        return b

    def decode(self, ids: list[int], errors: str = "replace") -> str:
        return b"".join(self.token_bytes(i) for i in ids).decode("utf-8", errors=errors)


# ------------------------------------------------------------------ the pack's tokenizer/ directory
def _gguf_metadata(path) -> dict:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from gguf_reader import GGUFFile
    return GGUFFile(pathlib.Path(path)).metadata


def extract(gguf_path, out_dir) -> dict:
    """Write the tokenizer into `<out_dir>/tokenizer/` so the engine never opens the weight shards for it."""
    return extract_metadata(_gguf_metadata(gguf_path), out_dir)


def extract_metadata(md: dict, out_dir) -> dict:
    """`extract` from GGUF tokenizer metadata held in a dict."""
    out = pathlib.Path(out_dir) / "tokenizer"
    out.mkdir(parents=True, exist_ok=True)
    tk = Tokenizer.from_metadata(md)
    cfg = {
        "model": "gpt2",
        "pre": tk.pre,
        "vocab_size": len(tk.tokens),
        "n_merges": len(tk.ranks),
        "special_ids": tk.special_ids,
        "add_bos_token": False,
        # shipped rather than re-derived by readers, so a port cannot lose the `\p{M}` classes
    }
    if tk.pre in PRE_PATTERNS:
        cfg["pre_patterns"] = PRE_PATTERNS[tk.pre]
        if tk.pre in SENTENCEPIECE:
            cfg["pre_pattern_source"] = "the checkpoint's tokenizer.json: SentencePiece-style BPE, a span between special tokens one piece"
        elif tk.pre in PRE_SOURCES:
            cfg["pre_pattern_source"] = "llama.cpp src/llama-vocab.cpp (LLAMA_VOCAB_PRE_TYPE_%s), applied in order" % PRE_SOURCES[tk.pre]
        else:
            cfg["pre_pattern_source"] = "the checkpoint's tokenizer.json (%s), applied in order" % tk.pre
    else:
        cfg["pre_pattern"] = QWEN35_PATTERN
        cfg["pre_pattern_source"] = "llama.cpp src/llama-vocab.cpp (LLAMA_VOCAB_PRE_TYPE_QWEN35)"
    (out / "vocab.json").write_text(json.dumps(tk.ids, ensure_ascii=False), encoding="utf-8")
    (out / "merges.txt").write_text("\n".join("%s %s" % k for k, _ in
                                              sorted(tk.ranks.items(), key=lambda kv: kv[1])), encoding="utf-8",
                                    newline="\n")
    (out / "token_type.json").write_text(json.dumps(tk.token_types), encoding="utf-8")
    (out / "tokenizer.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8",
                                        newline="\n")
    # fine-tunes change the chat template, so the model's own is shipped
    tpl = md.get("tokenizer.chat_template")
    if tpl:
        (out / "chat_template.jinja").write_text(tpl, encoding="utf-8", newline="\n")
    return cfg


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true", help="round-trip a corpus and report")
    args = ap.parse_args()
    cfg = extract(args.gguf, args.out)
    print("tokenizer/: vocab %d, merges %d, pre %s, specials %s"
          % (cfg["vocab_size"], cfg["n_merges"], cfg["pre"], cfg["special_ids"]))
    if args.check:
        tk = Tokenizer.from_gguf(args.gguf)
        corpus = ["", "Hello, world!", "  leading and trailing  ", "a\n\n\nb",
                  "def f(x):\n\treturn x  # comment\n", "\u4f60\u597d\uff0c\u4e16\u754c", "\u0645\u0631\u062d\u0628\u0627",
                  "\U0001f600\U0001f680\U0001f1fa\U0001f1f8", "e\u0301\u0301 combining", "\x00\x01\x7f control",
                  "\u00a0non-breaking\u00a0space", "1234567890", "MixedCASE_and-dashes", "\r\n\r\n", "\u2028\u2029",
                  "x" * 5000]
        bad = 0
        for s in corpus:
            ids = tk.encode(s)
            back = tk.decode(ids)
            if back != s:
                print("  *** ROUND TRIP FAILED *** %r -> %d ids -> %r" % (s[:40], len(ids), back[:40]))
                bad += 1
        print("round trip: %d strings, %d failed" % (len(corpus), bad))
        return 0 if bad == 0 else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
