"""A tiktoken-encoded checkpoint's tokenizer (Qwen4: `tiktoken.model`, no tokenizer.json) as the Hugging Face tokenizer.json
fields the converter reads (checkpoint.tokenizer_kv).

tiktoken.model is one `base64(token bytes) rank` line per BPE entry. tiktoken merges a piece by the lowest-ranked adjacent
pair whose concatenation is an entry, and a piece that is an entry is that token (ignore_merges). Basalt's tokenizer ranks
(left, right) pairs, so the merge list holds every split of every entry into two entries, ordered by the entry's rank: a
part of a split may rank above the entry it builds, and a single split per entry (the one the entry's own merging ends
with, or the lowest-ranked one) tokenizes differently from tiktoken.

Every id from the last entry up to `vocab_size` is a special token: the names tokenizer_config.json gives
(`added_tokens_decoder`), `<|reserved_token_ID|>` for the rest, as the checkpoint's tokenization_qwen4.py names them. All are
special (tiktoken encodes the literals of every one with allowed_special="all"), the FIM and repo ones included.
"""
from __future__ import annotations

import base64
import json
import pathlib

import model_sections as S


def _alphabet() -> dict[int, str]:
    bs = list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


BYTE_TO_CHAR = _alphabet()


def spell(raw: bytes) -> str:
    return "".join(BYTE_TO_CHAR[b] for b in raw)


def reserved_name(i: int) -> str:
    """The name of special id `i` that tokenizer_config.json does not name, as tokenization_qwen4.py gives it."""
    return f"<|reserved_token_{i}|>"


def read_ranks(path: pathlib.Path) -> dict[bytes, int]:
    """The entries of a tiktoken.model: token bytes -> rank. The ranks must be 0..n-1 (they are the token ids)."""
    ranks: dict[bytes, int] = {}
    for n, line in enumerate(pathlib.Path(path).read_bytes().splitlines(), 1):
        if not line.strip():
            continue
        try:
            b64, r = line.split()
            raw, rank = base64.b64decode(b64, validate=True), int(r)
        except ValueError:
            raise S.ConvertError(f"{path}:{n}: not a `base64-token rank` line") from None
        if raw in ranks:
            raise S.ConvertError(f"{path}:{n}: a duplicate token")
        ranks[raw] = rank
    if sorted(ranks.values()) != list(range(len(ranks))):
        raise S.ConvertError(f"{path}: the ranks are not 0..{len(ranks) - 1}")
    if any(bytes([b]) not in ranks for b in range(256)):
        raise S.ConvertError(f"{path}: a single byte is missing from the vocabulary")
    return ranks


def merges(ranks: dict[bytes, int]) -> list[str]:
    """`left right` lines in the byte alphabet: for each entry in rank order, every split into two entries."""
    out: list[str] = []
    for tok, rank in sorted(ranks.items(), key=lambda kv: kv[1]):
        splits = [(tok[:i], tok[i:]) for i in range(1, len(tok)) if tok[:i] in ranks and tok[i:] in ranks]
        splits.sort(key=lambda p: (ranks[p[0]], ranks[p[1]]))
        out.extend(f"{spell(a)} {spell(b)}" for a, b in splits)
    return out


def tokenizer_json(d: pathlib.Path, vocab_size: int) -> dict:
    """The Hugging Face tokenizer.json fields tokenizer_kv reads, from `d`/tiktoken.model and `d`/tokenizer_config.json."""
    ranks = read_ranks(d / "tiktoken.model")
    base = len(ranks)
    if vocab_size < base:
        raise S.ConvertError(f"tiktoken.model: {base} entries, beyond the vocabulary of {vocab_size}")
    cfg = json.loads((d / "tokenizer_config.json").read_text(encoding="utf-8"))
    names: dict[int, str] = {}
    for i, a in (cfg.get("added_tokens_decoder") or {}).items():
        i = int(i)
        if not base <= i < vocab_size:
            raise S.ConvertError(f"tokenizer_config.json: added token {a.get('content')!r} at id {i}, outside the special range {base}..{vocab_size - 1}")
        names[i] = a["content"]
    added = [{"id": i, "content": names.get(i, reserved_name(i)), "special": True} for i in range(base, vocab_size)]
    if len({a["content"] for a in added}) != len(added):
        raise S.ConvertError("tokenizer_config.json: two special tokens share a name")
    split = cfg.get("pretokenize_regex")
    return {
        "model": {"type": "BPE", "ignore_merges": True,
                  "vocab": {spell(raw): r for raw, r in ranks.items()}, "merges": merges(ranks)},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": split}, "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}]},
        "added_tokens": added,
    }
