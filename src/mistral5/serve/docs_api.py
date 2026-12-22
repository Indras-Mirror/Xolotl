"""The docs/ tree as read-only API for the console chat's tools: a section index, a search over it and a page or
section read. The directory is ROOT/docs, where a release archive puts it beside serve/; docs/community, docs/img and
docs/assets are web-only and never listed.

Search is forgiving: filler words are dropped, a word matches its plural and -ing/-ed forms, and a section needs only one
of the words. Sections rank by BM25: a word found in most sections ("basalt") weighs little, a rare one a lot, a heading
or file-name hit counts extra, and changelog, architecture, precision and ci pages rank after every other hit."""
import bisect
import collections
import heapq
import math
import os
import re
import threading
from pathlib import Path

from serve import ROOT

DOCS = ROOT / "docs"
SKIP = {"community", "img", "assets"}
TOP = 8                                   # sections a search returns
LOW = ("changelog/", "architecture/", "precision/", "ci/")   # pages that rank after all others
SNIPPET = 300                             # characters of each
READ_CAP = 16000                          # characters of one read
HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t#]*$")
FENCE = re.compile(r"^[ \t]*(```|~~~)")
TOKEN = re.compile(r"[\w-]+")
STOP = frozenset("a an and are as at be can could do does for from how i in is it me my of on or should the this to "
                 "what whats when where which who why will with you your about tell explain".split())
_HAY = 1
_FILE = 2
_BONUS = (0, 6, 3, 9)                     # heading and file-name hit weights by bitmask


def query_terms(query: str) -> list[str]:
    """The words of a query, lower-cased and stemmed, filler words dropped (all of them kept if nothing else is left). A
    flag like gpu-mode stays one word."""
    words = [w for w in re.split(r"[^\w-]+", (query or "").lower()) if w.strip("-")]
    kept = [w for w in words if w not in STOP] or words
    return list(dict.fromkeys(_stem(w) for w in kept))


def _stem(w: str) -> str:
    for suf in ("ing", "ies", "es", "ed", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[:-len(suf)]
    return w


class DocsError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


def _files(base: Path) -> list[tuple[str, str, int]]:
    out: list[tuple[str, str, int]] = []

    def walk(directory: Path | str, prefix: str, top: bool) -> None:
        with os.scandir(directory) as it:
            entries = sorted(it, key=lambda e: e.name)
        for e in entries:
            name = e.name
            if e.is_dir(follow_symlinks=False):
                if top and name in SKIP:
                    continue
                walk(e.path, f"{prefix}{name}/", False)
            elif name.endswith(".md") and e.is_file():
                out.append((f"{prefix}{name}", e.path, e.stat().st_mtime_ns))

    walk(base, "", True)
    return out


def split_sections(text: str) -> list[dict]:
    """Every heading's section as {level, heading, body, start, end}: the body runs to the next heading of any level, `start`
    to `end` (lines) to the next of the same or a higher one. Text before the first heading is level 0. Headings inside
    fenced code are not headings."""
    lines = text.replace("\r\n", "\n").split("\n")
    marks, fence = [(0, 0, "")], None
    for i, line in enumerate(lines):
        f = FENCE.match(line)
        if f:
            fence = None if fence == f.group(1) else fence or f.group(1)
            continue
        m = None if fence else HEADING.match(line)
        if m:
            marks.append((i, len(m.group(1)), m.group(2).strip()))
    out = []
    for n, (i, level, heading) in enumerate(marks):
        nxt = marks[n + 1][0] if n + 1 < len(marks) else len(lines)
        end = next((j for j, lv, _ in marks[n + 1:] if lv <= level), len(lines)) if level else nxt
        out.append({"level": level, "heading": heading, "body": "\n".join(lines[i + (1 if level else 0):nxt]).strip(),
                    "start": i, "end": end})
    return [s for s in out if s["level"] or s["body"]]


class DocsIndex:
    def __init__(self, base: Path | None = None):
        self.base = DOCS if base is None else base
        self.lock = threading.Lock()
        self.stamp: tuple | None = None
        self.sections: list[dict] = []
        self._index: tuple = ([], [], [], [], [])

    def available(self) -> bool:
        return self.base.is_dir()

    def _load(self) -> tuple:
        if not self.available():
            raise DocsError(503, "docs not found")
        files = _files(self.base)
        stamp = tuple((path, mtime) for _, path, mtime in files)
        with self.lock:
            if stamp != self.stamp:
                sections: list[dict] = []
                word_counts: list[int] = []
                changelog: list[bool] = []
                raw_postings: dict[str, list[tuple[int, int, int]]] = collections.defaultdict(list)
                for rel, path, _ in files:
                    stem = Path(path).stem
                    title = stem
                    is_cl = rel.startswith("changelog/")
                    file_toks = set(TOKEN.findall(rel.lower()))
                    for s in split_sections(Path(path).read_text("utf-8", errors="replace")):
                        if s["level"] == 1 and title == stem:
                            title = s["heading"]
                        heading = s["heading"] or title
                        body = s["body"]
                        idx = len(sections)
                        sections.append({"path": rel, "heading": heading, "body": body})
                        word_counts.append(len(body.split()) + 1)
                        changelog.append(is_cl)
                        text_counts = collections.Counter(TOKEN.findall(body.lower()))
                        hay_toks = set(TOKEN.findall(heading.lower()))
                        for tok, cnt in text_counts.items():
                            fl = (_HAY if tok in hay_toks else 0) | (_FILE if tok in file_toks else 0)
                            raw_postings[tok].append((idx, cnt, fl))
                        for tok in hay_toks:
                            if tok not in text_counts:
                                raw_postings[tok].append((idx, 0, _HAY | (_FILE if tok in file_toks else 0)))
                        for tok in file_toks:
                            if tok not in text_counts and tok not in hay_toks:
                                raw_postings[tok].append((idx, 0, _FILE))
                n = len(sections)
                avg = sum(word_counts) / max(n, 1)
                norm = [1.2 * (0.7 + 0.3 * w / avg) for w in word_counts] if n else []
                vocab = sorted(raw_postings)
                postings = [raw_postings[t] for t in vocab]
                self.sections = sections
                self._index = (sections, vocab, postings, norm, changelog)
                self.stamp = stamp
            return self._index

    def search(self, query: str) -> list[dict]:
        terms = query_terms(query)
        if not terms:
            raise DocsError(400, "q is empty: give words to search for")
        sections, vocab, postings, norm, changelog = self._load()
        n = len(sections)
        if not n:
            return []
        n_vocab = len(vocab)
        scores: dict[int, float] = {}
        scores_get = scores.get
        for t in terms:
            lo = bisect.bisect_left(vocab, t)
            if lo == n_vocab or not vocab[lo].startswith(t):
                continue
            hi = bisect.bisect_left(vocab, t[:-1] + chr(ord(t[-1]) + 1), lo)
            # a word that continues the term with "_" is another identifier (basalt_kv_refused_total), not an inflection
            ks = [k for k in range(lo, hi) if vocab[k][len(t):len(t) + 1] != "_"]
            if not ks:
                continue
            if len(ks) == 1:
                plist = postings[ks[0]]
                df = len(plist)
                idf_t = math.log(1 + (n - df + 0.5) / (df + 0.5))
                for idx, text_tf, fl in plist:
                    tf = text_tf + _BONUS[fl]
                    scores[idx] = scores_get(idx, 0.0) + idf_t * tf * 2.2 / (tf + norm[idx])
            else:
                term_text: dict[int, int] = {}
                term_flags: dict[int, int] = {}
                tt_get = term_text.get
                tf_get = term_flags.get
                for k in ks:
                    for idx, text_tf, fl in postings[k]:
                        term_text[idx] = tt_get(idx, 0) + text_tf
                        if fl:
                            term_flags[idx] = tf_get(idx, 0) | fl
                df = len(term_text)
                idf_t = math.log(1 + (n - df + 0.5) / (df + 0.5))
                for idx, text_tf in term_text.items():
                    tf = text_tf + _BONUS[tf_get(idx, 0)]
                    scores[idx] = scores_get(idx, 0.0) + idf_t * tf * 2.2 / (tf + norm[idx])
        if not scores:
            return []
        scored = [(sections[idx]["path"].startswith(LOW), -(score * 0.5 if changelog[idx] else score),
                   sections[idx]["path"], sections[idx]["heading"], idx)
                  for idx, score in scores.items()]
        top = heapq.nsmallest(TOP, scored)
        return [{"path": sections[idx]["path"], "heading": sections[idx]["heading"],
                 "snippet": _snippet(sections[idx]["body"], terms)}
                for *_, idx in top]

    def read(self, path: str, section: str | None = None) -> dict:
        if not self.available():
            raise DocsError(503, "docs not found")
        base = self.base.resolve()
        if not path or "\x00" in path or not path.endswith(".md"):
            raise DocsError(400, "path must be a .md file under docs/")
        target = (base / path).resolve()
        if not target.is_relative_to(base) or not target.is_file() or target.relative_to(base).parts[0] in SKIP:
            raise DocsError(400, "path must be a .md file under docs/")
        text = target.read_text("utf-8", errors="replace").replace("\r\n", "\n")
        rel = target.relative_to(base).as_posix()
        if section:
            lines = text.split("\n")
            want = section.strip().lstrip("#").strip().lower()
            heads = [s for s in split_sections(text) if s["level"]]
            hit = next((s for s in heads if s["heading"].lower() == want), None)
            if hit is None:
                names = "; ".join(s["heading"] for s in heads[:40])
                raise DocsError(404, f"no section {section!r} in {rel}; its headings: {names}")
            text = "\n".join(lines[hit["start"]:hit["end"]]).strip()
        truncated = len(text) > READ_CAP
        if truncated:
            text = text[:READ_CAP] + f"\n\n[truncated at {READ_CAP} characters; ask for a section to read the rest]"
        return {"path": rel, "section": section or None, "content": text, "truncated": truncated}


def _snippet(body: str, terms: list[str]) -> str:
    flat = re.sub(r"\s+", " ", body).strip()
    low = flat.lower()
    at = min((i for i in (low.find(t) for t in terms) if i >= 0), default=0)
    start = max(0, at - SNIPPET // 3)
    if start:
        start = flat.rfind(" ", 0, start) + 1
    cut = flat[start:start + SNIPPET]
    return ("..." if start else "") + cut + ("..." if start + SNIPPET < len(flat) else "")


INDEX = DocsIndex()
