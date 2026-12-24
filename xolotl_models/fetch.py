"""Resumable, part-aware Hugging Face downloader for the IndrasMirror model repos - pure Python 3.10+ stdlib, runs on
Linux and Windows.

    python -m xolotl_models.fetch <repo> <path-or-logical-file>... --dest DIR [--revision R] [--workers N]
        [--keep-parts] [--dry-run] [--json]

Library use:

    pl = plan("IndrasMirror/<repo>", ["Model.gguf"], dest)   # expands Model.gguf -> its .part-NN-of-MM files + join
    pl.check_disk()
    fetch(pl, workers=4, progress=print)

Why this exists: the IndrasMirror repos publish multi-GB models as byte-range parts (`<file>.part-NN-of-MM`) with a GNU
`SHA256SUMS` file, and the large LFS downloads routinely hit a TCP connection that stops delivering bytes without ever
closing (stuck in CLOSE-WAIT).  Every transfer therefore has a stall watchdog, Range resume into `<path>.incomplete`,
size + sha256 verification, an atomic rename, and parts are joined progressively so peak disk use is ~X + one part
rather than 2X.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import posixpath
import re
import shutil
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

HF = "https://huggingface.co"  # base URL; tests monkeypatch this to a local server
USER_AGENT = "xolotl-fetch/1.0"
SESSION_NAME = ".xolotl-fetch.json"
DISK_HEADROOM = 2 * (1 << 30)  # 2 GiB kept free beyond the plan's peak need
READ_CHUNK = 1 << 20
JOIN_CHUNK = 4 << 20
PART_RE = re.compile(r"^(?P<base>.+)\.part-(?P<num>\d+)-of-(?P<total>\d+)$")
CONTENT_RANGE_RE = re.compile(r"^\s*bytes\s+(\d+)-(\d+)/(\d+|\*)\s*$")


class FetchError(RuntimeError):
    """Base error for fetch/plan failures."""


class DiskError(FetchError):
    """Not enough free space at the destination."""


class CorruptError(FetchError):
    """A downloaded or joined file failed size/sha256 verification."""


class NotFoundError(FetchError):
    """A wanted file (or its parts) is not present in the repo."""


class _Retryable(Exception):
    """A transient transfer failure: stall, reset, 5xx, premature close."""


# --- HTTP -------------------------------------------------------------------

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Disable urllib's automatic redirects so we can strip the token per hop."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect())
_TRUSTED_SUFFIX = "huggingface.co"


def _host(url: str) -> str:
    return (urllib.parse.urlsplit(url).hostname or "").lower()


def _is_trusted_host(url: str) -> bool:
    """Only send the HF token to huggingface.co (or subdomains) and to the configured HF base host."""
    h = _host(url)
    if not h:
        return False
    return h == _host(HF) or h == _TRUSTED_SUFFIX or h.endswith("." + _TRUSTED_SUFFIX)


def _open(url: str, token: str | None = None, headers: dict | None = None, timeout: float = 60,
          method: str = "GET"):
    """Open a URL following redirects manually.  The Authorization header is dropped on hops to untrusted hosts and
    the other headers (notably Range) are preserved."""
    hops = 0
    while True:
        hdrs = {"User-Agent": USER_AGENT}
        if headers:
            hdrs.update(headers)
        if token and _is_trusted_host(url):
            hdrs["Authorization"] = "Bearer " + token
        req = urllib.request.Request(url, headers=hdrs, method=method)
        try:
            return _OPENER.open(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            if e.code in (301, 302, 303, 307, 308):
                loc = e.headers.get("Location") if e.headers else None
                e.close()
                if not loc:
                    raise FetchError(f"redirect without Location from {url}")
                hops += 1
                if hops > 10:
                    raise FetchError(f"too many redirects for {url}")
                url = urllib.parse.urljoin(url, loc)
                continue
            raise


def _token(token: str | None = None) -> str | None:
    return token if token is not None else (os.environ.get("HF_TOKEN") or None)


def _quote_path(path: str) -> str:
    return urllib.parse.quote(path, safe="/")


def repo_files(repo: str, revision: str = "main", token: str | None = None) -> tuple[str, dict]:
    """Return (commit_sha, {path: {"size": int|None, "sha256": str|None}}) for a HF model repo at a revision."""
    tok = _token(token)
    url = f"{HF}/api/models/{repo}/revision/{urllib.parse.quote(revision, safe='')}?blobs=true"
    try:
        with _open(url, tok, timeout=60) as r:
            data = json.load(r)
    except urllib.error.HTTPError as e:
        raise FetchError(f"cannot read repo metadata for {repo}@{revision}: HTTP {e.code}") from e
    commit = data.get("sha") or ""
    files: dict[str, dict] = {}
    for sib in data.get("siblings") or []:
        path = sib.get("rfilename")
        if not path:
            continue
        size = sib.get("size")
        lfs = sib.get("lfs") or {}
        files[path] = {
            "size": int(size) if size is not None else None,
            "sha256": lfs.get("sha256") or None,
        }
    return commit, files


# --- Plan -------------------------------------------------------------------

@dataclass
class Download:
    path: str
    url: str
    size: int | None
    sha256: str | None


@dataclass
class Join:
    path: str
    parts: list[str]
    size: int | None
    sha256: str | None


@dataclass
class Plan:
    repo: str
    revision: str
    commit: str
    dest: Path
    downloads: list[Download] = field(default_factory=list)
    joins: list[Join] = field(default_factory=list)
    token: str | None = None

    @property
    def total_bytes(self) -> int:
        return sum(d.size or 0 for d in self.downloads)

    @property
    def disk_needed(self) -> int:
        """Additional space to fetch the files not already verified at the destination."""
        return sum(self._disk_bytes())

    def _disk_bytes(self) -> tuple[int, int]:
        """Bytes kept after fetching, and temporary space needed while joining parts."""
        sess = _Session(Path(self.dest) / SESSION_NAME)
        # Count all parts of an unfinished join, even if some are already on disk.
        parts = {p for j in self.joins for p in j.parts}
        sizes = {d.path: d.size or 0 for d in self.downloads
                 if d.path in parts or not sess.matches(d.path, d.size, d.sha256)}
        extra = 0
        for j in self.joins:
            if sess.matches(j.path, j.size, j.sha256):
                for p in j.parts:
                    sizes.pop(p, None)
            else:
                # Each part is appended before it is deleted.
                extra += max((sizes.get(p, 0) for p in j.parts), default=0)
        return sum(sizes.values()), extra

    def check_disk(self, headroom: int = DISK_HEADROOM) -> int:
        """Raise DiskError when free space at dest is below disk_needed + headroom.  Returns free bytes."""
        _, free = _disk_space(self.dest)
        _check_space(self.dest, free, self.disk_needed, headroom)
        return free


def check_disk_for_plans(plans: list[Plan]) -> int:
    """Check each filesystem before sequential downloads. Return the peak across all destinations."""
    kept: dict[int, int] = {}
    peak = 0
    for pl in plans:
        device, free = _disk_space(pl.dest)
        size, extra = pl._disk_bytes()
        # Earlier files remain on the drive, but their join space is available again.
        kept[device] = kept.get(device, 0) + size
        _check_space(pl.dest, free, kept[device] + extra, DISK_HEADROOM)
        peak = max(peak, sum(kept.values()) + extra)
    return peak


def _disk_space(dest: Path) -> tuple[int, int]:
    probe = Path(dest)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return probe.stat().st_dev, _disk_free(probe)


def _check_space(dest: Path, free: int, peak: int, headroom: int) -> None:
    need = peak + headroom
    if free < need:
        raise DiskError(
            f"not enough disk space at {dest}: need {_human(need)} ({_human(peak)} download peak "
            f"+ {_human(headroom)} headroom), free {_human(free)}")


def _disk_free(path: Path) -> int:
    return shutil.disk_usage(str(path)).free


def parse_sha256sums(text: str) -> dict[str, str]:
    """Parse GNU sha256sum output (`<hex>  <path>` / `<hex> *<path>`) into {path: hex}."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        digest, name = parts[0].lower(), parts[1].strip()
        if name.startswith("*"):
            name = name[1:]
        while name.startswith("./"):
            name = name[2:]
        if len(digest) == 64 and all(c in "0123456789abcdef" for c in digest):
            out[name.lstrip("/")] = digest
    return out


def _merge_sums(sums: dict[str, str], text: str, directory: str, files: dict) -> None:
    """Merge a SHA256SUMS found in `directory` into the plan-wide map.  Entries may be relative either to the repo
    root or to the directory holding SHA256SUMS."""
    for name, digest in parse_sha256sums(text).items():
        prefixed = f"{directory}/{name}" if directory else name
        if not directory:
            sums[prefixed] = digest
        elif prefixed in files:
            sums[prefixed] = digest
        elif name in files:
            sums[name] = digest
        else:
            sums[prefixed] = digest


def _find_parts(files: dict, logical: str) -> list[str]:
    """Find `<logical>.part-NN-of-MM` files for a logical file; validate the numbering is complete."""
    found: list[tuple[int, int, str]] = []
    for p in files:
        m = PART_RE.match(p)
        if m and m.group("base") == logical:
            found.append((int(m.group("num")), int(m.group("total")), p))
    if not found:
        return []
    totals = {t for _, t, _ in found}
    if len(totals) != 1:
        raise FetchError(f"inconsistent part counts for {logical}: {sorted(totals)}")
    total = totals.pop()
    found.sort()
    nums = [n for n, _, _ in found]
    if nums != list(range(1, total + 1)):
        raise FetchError(f"missing parts for {logical}: have {nums}, expected 1..{total}")
    return [p for _, _, p in found]


def plan(repo: str, wanted: list[str], dest: str | os.PathLike, revision: str = "main") -> Plan:
    """Resolve wanted repo paths / logical part-files against the repo, pinning URLs to the commit sha and reading
    SHA256SUMS from the repo root and relevant directories."""
    tok = _token(None)
    commit, files = repo_files(repo, revision, tok)
    if not commit:
        raise FetchError(f"no commit sha in metadata for {repo}@{revision}")
    pl = Plan(repo=repo, revision=revision, commit=commit, dest=Path(dest), token=tok)
    seen: set[str] = set()
    sum_dirs: set[str] = {""}

    def add_download(path: str) -> Download:
        if path in seen:
            return next(d for d in pl.downloads if d.path == path)
        meta = files.get(path)
        if meta is None:
            raise NotFoundError(f"{path!r} is not in {repo}@{revision}")
        seen.add(path)
        url = f"{HF}/{repo}/resolve/{commit}/{_quote_path(path)}"
        dl = Download(path=path, url=url, size=meta["size"], sha256=meta["sha256"])
        pl.downloads.append(dl)
        sum_dirs.add(posixpath.dirname(path))
        return dl

    for w in wanted:
        w = w.lstrip("/")
        if w in files:
            add_download(w)
            continue
        parts = _find_parts(files, w)
        if not parts:
            raise NotFoundError(
                f"no file {w!r} and no {w}.part-NN-of-MM parts in {repo}@{revision}")
        for p in parts:
            add_download(p)
        size = sum(files[p]["size"] or 0 for p in parts) if all(files[p]["size"] is not None for p in parts) else None
        pl.joins.append(Join(path=w, parts=parts, size=size, sha256=None))
        sum_dirs.add(posixpath.dirname(w))

    sums: dict[str, str] = {}
    for d in sorted(sum_dirs):
        spath = f"{d}/SHA256SUMS" if d else "SHA256SUMS"
        if spath not in files:
            continue
        url = f"{HF}/{repo}/resolve/{commit}/{_quote_path(spath)}"
        try:
            with _open(url, tok, timeout=60) as r:
                text = r.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                continue
            raise FetchError(f"cannot read {spath} from {repo}: HTTP {e.code}") from e
        _merge_sums(sums, text, d, files)

    for dl in pl.downloads:
        if dl.path in sums:
            dl.sha256 = sums[dl.path]
    for j in pl.joins:
        j.sha256 = sums.get(j.path)
        if j.size is None:
            sizes = {d.path: d.size for d in pl.downloads}
            if all(sizes.get(p) is not None for p in j.parts):
                j.size = sum(sizes[p] for p in j.parts)
    return pl


# --- Session record ---------------------------------------------------------

class _Session:
    """`<dest>/.xolotl-fetch.json`: verified files -> {size, sha256, mtime_ns} so re-runs skip them without hashing."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.data: dict = {}
        if path.exists():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.data = loaded
            except (ValueError, OSError):
                self.data = {}

    def matches(self, path: str, size: int | None, sha256: str | None) -> bool:
        """Check the session record without hashing, updating or deleting any files."""
        with self.lock:
            rec = self.data.get(path)
        if not isinstance(rec, dict):
            return False
        try:
            st = (self.path.parent / path).stat()
        except OSError:
            return False
        return (rec.get("size") == st.st_size and rec.get("mtime_ns") == st.st_mtime_ns
                and (size is None or st.st_size == size)
                and (sha256 is None or rec.get("sha256") == sha256))

    def set(self, path: str, size: int, sha256: str, mtime_ns: int) -> None:
        with self.lock:
            self.data[path] = {"size": size, "sha256": sha256, "mtime_ns": mtime_ns}
            self._flush()

    def remove(self, path: str) -> None:
        with self.lock:
            if self.data.pop(path, None) is not None:
                self._flush()

    def _flush(self) -> None:
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.data, indent=1, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(READ_CHUNK)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _skip_or_clean(dest: Path, sess: _Session, path: str, size: int | None, sha256: str | None) -> bool:
    """True when the final file is already present and verified (from the session record without re-hashing, or by
    hashing it when the record is missing/stale).  A bad existing file is deleted."""
    if sess.matches(path, size, sha256):
        return True
    final = dest / path
    if not final.exists():
        return False
    st = final.stat()
    if size is None or st.st_size == size:
        got = _sha256_file(final)
        if sha256 is None or got == sha256:
            sess.set(path, st.st_size, got, st.st_mtime_ns)
            return True
    final.unlink(missing_ok=True)
    sess.remove(path)
    return False


# --- Progress ---------------------------------------------------------------

class _Reporter:
    def __init__(self, cb):
        self.cb = cb
        self.lock = threading.Lock()
        self.last_t: dict[str, float] = {}
        self.last_done: dict[str, int] = {}

    def emit(self, event: str, path: str, done: int = 0, total: int = 0, **extra) -> None:
        if self.cb is None:
            return
        now = time.monotonic()
        with self.lock:
            if event == "bytes":
                lt = self.last_t.get(path)
                ld = self.last_done.get(path, 0)
                if lt is not None and now - lt < 0.5:
                    return
                rate = (done - ld) / max(now - lt, 1e-6) if lt is not None else 0.0
                self.last_t[path] = now
                self.last_done[path] = done
            else:
                rate = 0.0
                if event == "start":
                    self.last_t[path] = now
                    self.last_done[path] = done
                ev = {"event": event, "path": path, "done": done, "total": total, "rate_bps": rate}
                ev.update({k: v for k, v in extra.items() if v is not None})
                self._call(ev)
                return
            ev = {"event": event, "path": path, "done": done, "total": total, "rate_bps": rate}
        self._call(ev)

    def _call(self, ev: dict) -> None:
        try:
            self.cb(ev)
        except Exception:
            pass


# --- Transfer ---------------------------------------------------------------

def _pull_single(dl: Download, incomplete: Path, token: str | None, stall_s: float, retries: int,
                 reporter: _Reporter) -> str | None:
    """Download `dl` into `incomplete` with Range resume and stall watchdog.  Returns the sha256 digest when the whole
    file was hashed while streaming, else None (caller hashes the file)."""
    attempt = 0
    while True:
        have = incomplete.stat().st_size if incomplete.exists() else 0
        if dl.size is not None:
            if have > dl.size:
                incomplete.unlink(missing_ok=True)
                have = 0
            if have >= dl.size:
                return None
        try:
            return _single_stream(dl, incomplete, have, token, stall_s, reporter)
        except _Retryable as e:
            attempt += 1
            if attempt > retries:
                raise FetchError(f"download failed for {dl.path}: {e} (after {retries} retries)") from e
            reporter.emit("retry", dl.path, have, dl.size or 0, error=str(e))
            time.sleep(min(8.0, 0.25 * (2 ** (attempt - 1))))


def _single_stream(dl: Download, incomplete: Path, have: int, token: str | None, stall_s: float,
                   reporter: _Reporter) -> str | None:
    headers = {"Range": f"bytes={have}-"} if have > 0 else None
    try:
        resp = _open(dl.url, token, headers=headers, timeout=stall_s)
    except urllib.error.HTTPError as e:
        if e.code == 416 and have > 0 and dl.size is not None and have >= dl.size:
            return None
        if e.code in (408, 425, 429) or 500 <= e.code < 600:
            raise _Retryable(f"HTTP {e.code}")
        raise FetchError(f"HTTP {e.code} for {dl.url}") from e
    except (OSError, http.client.HTTPException) as e:
        raise _Retryable(f"{type(e).__name__}: {e}") from e

    total = dl.size
    with resp:
        status = resp.status
        if have > 0 and status == 200:
            have = 0  # server ignored Range: start over
        elif status == 206:
            m = CONTENT_RANGE_RE.match(resp.headers.get("Content-Range") or "")
            if not m or int(m.group(1)) != have:
                raise _Retryable(f"bad Content-Range {resp.headers.get('Content-Range')!r}")
            if total is None and m.group(3) != "*":
                total = int(m.group(3))
        elif status != 200:
            raise _Retryable(f"HTTP {status}")
        if total is None and have == 0:
            cl = resp.headers.get("Content-Length")
            if cl and cl.isdigit():
                total = int(cl)
        mode = "ab" if have > 0 else "wb"
        hasher = hashlib.sha256() if have == 0 else None
        done = have
        incomplete.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(incomplete, mode) as f:
                while True:
                    chunk = resp.read1(READ_CHUNK)
                    if not chunk:
                        break
                    f.write(chunk)
                    if hasher is not None:
                        hasher.update(chunk)
                    done += len(chunk)
                    reporter.emit("bytes", dl.path, done, total or 0)
        except (TimeoutError, socket.timeout):
            raise _Retryable(f"stalled: no bytes for {stall_s:g}s")
        except (OSError, http.client.HTTPException) as e:
            raise _Retryable(f"{type(e).__name__}: {e}") from e
        if total is not None and done < total:
            raise _Retryable(f"connection closed at {done}/{total}")
        if hasher is not None and (total is None or done == total):
            return hasher.hexdigest()
        return None


def _pull_multi(dl: Download, incomplete: Path, token: str | None, conns: int, stall_s: float, retries: int,
                reporter: _Reporter) -> str:
    """Download with `conns` parallel Range streams into per-segment temp files, then concatenate + hash into
    `incomplete`.  Returns the sha256 digest.  Requires known size and Range support."""
    total = dl.size
    assert total is not None
    n = max(1, min(conns, total))
    bounds: list[tuple[int, int]] = []
    base, rest = divmod(total, n)
    pos = 0
    for i in range(n):
        sz = base + (1 if i < rest else 0)
        bounds.append((pos, pos + sz - 1))
        pos += sz
    seg_paths = [incomplete.with_name(incomplete.name + f".seg{i}") for i in range(n)]
    seg_done = [0] * n
    lock = threading.Lock()
    if incomplete.exists():
        incomplete.unlink()

    def fetch_seg(i: int) -> None:
        start, end = bounds[i]
        seg_size = end - start + 1
        sp = seg_paths[i]
        attempt = 0
        while True:
            have = sp.stat().st_size if sp.exists() else 0
            if have > seg_size:
                sp.unlink()
                have = 0
            if have >= seg_size:
                with lock:
                    seg_done[i] = seg_size
                return
            try:
                resp = _open(dl.url, token, headers={"Range": f"bytes={start + have}-{end}"}, timeout=stall_s)
                try:
                    if resp.status != 206:
                        raise _Retryable(f"expected 206, got {resp.status}")
                    m = CONTENT_RANGE_RE.match(resp.headers.get("Content-Range") or "")
                    if not m or int(m.group(1)) != start + have:
                        raise _Retryable(f"bad Content-Range {resp.headers.get('Content-Range')!r}")
                    with resp, open(sp, "ab" if have else "wb") as f:
                        while True:
                            chunk = resp.read1(64 << 10)
                            if not chunk:
                                break
                            f.write(chunk)
                            have += len(chunk)
                            with lock:
                                seg_done[i] = have
                                cur = sum(seg_done)
                            reporter.emit("bytes", dl.path, cur, total)
                    if have < seg_size:
                        raise _Retryable(f"segment closed at {have}/{seg_size}")
                finally:
                    try:
                        resp.close()
                    except Exception:
                        pass
                return
            except urllib.error.HTTPError as e:
                err: Exception = _Retryable(f"HTTP {e.code}")
                if not (e.code in (408, 425, 429) or 500 <= e.code < 600):
                    raise FetchError(f"HTTP {e.code} for {dl.url}") from e
            except (TimeoutError, socket.timeout):
                err = _Retryable(f"stalled: no bytes for {stall_s:g}s")
            except (OSError, http.client.HTTPException, _Retryable) as e:
                err = e if isinstance(e, _Retryable) else _Retryable(f"{type(e).__name__}: {e}")
            attempt += 1
            if attempt > retries:
                raise FetchError(f"download failed for {dl.path} segment {i}: {err} (after {retries} retries)") from err
            reporter.emit("retry", dl.path, sum(seg_done), total, error=str(err))
            time.sleep(min(8.0, 0.25 * (2 ** (attempt - 1))))

    with ThreadPoolExecutor(max_workers=n) as ex:
        for fut in [ex.submit(fetch_seg, i) for i in range(n)]:
            fut.result()

    hasher = hashlib.sha256()
    incomplete.parent.mkdir(parents=True, exist_ok=True)
    with open(incomplete, "wb") as out:
        for sp in seg_paths:
            with open(sp, "rb") as f:
                while True:
                    chunk = f.read(JOIN_CHUNK)
                    if not chunk:
                        break
                    hasher.update(chunk)
                    out.write(chunk)
            sp.unlink(missing_ok=True)
    return hasher.hexdigest()


def _cleanup_partials(incomplete: Path) -> None:
    incomplete.unlink(missing_ok=True)
    for p in incomplete.parent.glob(incomplete.name + ".seg*"):
        p.unlink(missing_ok=True)


# --- fetch ------------------------------------------------------------------

def fetch(pl: Plan, workers: int = 4, conns_per_file: int = 1, progress=None, keep_parts: bool = False,
          stall_s: float = 60, retries: int = 8) -> None:
    """Download and join everything in `pl`.  Raises FetchError (DiskError / CorruptError subclasses) on failure."""
    dest = Path(pl.dest)
    dest.mkdir(parents=True, exist_ok=True)
    reporter = _Reporter(progress)
    sess = _Session(dest / SESSION_NAME)
    token = _token(pl.token)
    downloads_by_path = {d.path: d for d in pl.downloads}
    part_owner: dict[str, Join] = {}
    for j in pl.joins:
        for p in j.parts:
            part_owner[p] = j

    # Decide which joins need running and which parts were already consumed by an earlier interrupted join.
    join_jobs: list[tuple[Join, int, int]] = []
    skip_download: set[str] = set()
    for j in pl.joins:
        if _skip_or_clean(dest, sess, j.path, j.size, j.sha256):
            skip_download.update(j.parts)
            reporter.emit("done", j.path, j.size or 0, j.size or 0)
            continue
        inc_join = dest / (j.path + ".incomplete-join")
        existing = inc_join.stat().st_size if inc_join.exists() else 0
        sizes = {d.path: d.size for d in pl.downloads}
        acc = 0
        start_idx = 0
        if existing:
            aligned = True
            for i, p in enumerate(j.parts):
                ps = sizes.get(p)
                if ps is None:
                    aligned = False
                    break
                if acc + ps <= existing:
                    acc += ps
                    start_idx = i + 1
                else:
                    break
            existing = acc if aligned else 0
            inc_join.parent.mkdir(parents=True, exist_ok=True)
            if aligned:
                with open(inc_join, "r+b") as f:
                    f.truncate(existing)
            else:
                inc_join.unlink(missing_ok=True)
        skip_download.update(j.parts[:start_idx])
        if j.size is None:
            known = [downloads_by_path[p].size for p in j.parts if p in downloads_by_path]
            if len(known) == len(j.parts) and all(s is not None for s in known):
                j.size = sum(known)
        join_jobs.append((j, start_idx, existing))

    errors: list[Exception] = []
    errors_lock = threading.Lock()
    part_state: dict[str, str] = {}
    cond = threading.Condition()

    def record_error(e: Exception) -> None:
        with errors_lock:
            errors.append(e)

    def join_worker(j: Join, start_idx: int, existing: int) -> None:
        inc_join = dest / (j.path + ".incomplete-join")
        final = dest / j.path
        try:
            final.parent.mkdir(parents=True, exist_ok=True)
            inc_join.parent.mkdir(parents=True, exist_ok=True)
            total = j.size or 0
            done = existing
            hasher = hashlib.sha256() if existing == 0 else None
            with open(inc_join, "ab" if existing > 0 else "wb") as out:
                for p in j.parts[start_idx:]:
                    with cond:
                        while p not in part_state:
                            cond.wait(timeout=0.5)
                        st = part_state[p]
                    if st != "ok":
                        raise FetchError(f"join {j.path}: part {p} failed to download")
                    src = dest / p
                    with open(src, "rb") as f:
                        while True:
                            chunk = f.read(JOIN_CHUNK)
                            if not chunk:
                                break
                            out.write(chunk)
                            if hasher is not None:
                                hasher.update(chunk)
                            done += len(chunk)
                            reporter.emit("bytes", j.path, done, total)
                    if not keep_parts:
                        src.unlink(missing_ok=True)
                        sess.remove(p)
            size = inc_join.stat().st_size
            if j.size is not None and size != j.size:
                raise CorruptError(
                    f"joined file {j.path}: size {size} != expected {j.size} (left as {inc_join.name})")
            digest = hasher.hexdigest() if hasher is not None else _sha256_file(inc_join)
            if j.sha256 and digest != j.sha256:
                raise CorruptError(
                    f"joined file {j.path}: sha256 {digest} != expected {j.sha256} (left as {inc_join.name})")
            os.replace(inc_join, final)
            st = final.stat()
            sess.set(j.path, st.st_size, digest, st.st_mtime_ns)
            reporter.emit("joined", j.path, size, j.size or size)
            reporter.emit("done", j.path, size, j.size or size)
        except Exception as e:  # noqa: BLE001 - reported to the main thread
            reporter.emit("error", j.path, 0, j.size or 0, error=str(e))
            record_error(e)

    def download_task(dl: Download) -> None:
        path = dl.path
        ok = False
        try:
            if _skip_or_clean(dest, sess, path, dl.size, dl.sha256):
                reporter.emit("done", path, dl.size or 0, dl.size or 0)
                ok = True
                return
            final = dest / path
            final.parent.mkdir(parents=True, exist_ok=True)
            incomplete = dest / (path + ".incomplete")
            if dl.size == 0:
                final.write_bytes(b"")
                st = final.stat()
                sess.set(path, 0, hashlib.sha256().hexdigest(), st.st_mtime_ns)
                reporter.emit("verified", path, 0, 0)
                reporter.emit("done", path, 0, 0)
                ok = True
                return
            reporter.emit("start", path, incomplete.stat().st_size if incomplete.exists() else 0, dl.size or 0)
            corrupt_tries = 0
            while True:
                if conns_per_file > 1 and dl.size:
                    streamed: str | None = _pull_multi(dl, incomplete, token, conns_per_file, stall_s, retries, reporter)
                else:
                    streamed = _pull_single(dl, incomplete, token, stall_s, retries, reporter)
                size = incomplete.stat().st_size
                got = streamed if streamed is not None else _sha256_file(incomplete)
                bad = None
                if dl.size is not None and size != dl.size:
                    bad = f"size {size} != expected {dl.size}"
                elif dl.sha256 and got != dl.sha256:
                    bad = f"sha256 {got} != expected {dl.sha256}"
                if bad is None:
                    break
                _cleanup_partials(incomplete)
                corrupt_tries += 1
                if corrupt_tries > 1:
                    raise CorruptError(f"corrupt download {path}: {bad}")
                reporter.emit("retry", path, 0, dl.size or 0, error=f"corrupt ({bad}); re-downloading")
            os.replace(incomplete, final)
            st = final.stat()
            sess.set(path, st.st_size, got, st.st_mtime_ns)
            reporter.emit("verified", path, st.st_size, dl.size or st.st_size)
            reporter.emit("done", path, st.st_size, dl.size or st.st_size)
            ok = True
        except Exception as e:  # noqa: BLE001 - reported to the main thread
            reporter.emit("error", path, dl.size or 0, dl.size or 0, error=str(e))
            record_error(e)
        finally:
            if path in part_owner:
                with cond:
                    part_state[path] = "ok" if ok else "error"
                    cond.notify_all()

    def download_wrapper(dl: Download) -> None:
        download_task(dl)

    outputs: list[threading.Thread] = []
    for j, start_idx, existing in join_jobs:
        t = threading.Thread(target=join_worker, args=(j, start_idx, existing), name=f"join-{j.path}", daemon=True)
        outputs.append(t)
        t.start()

    todo = [d for d in pl.downloads if d.path not in skip_download]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futures = [ex.submit(download_wrapper, d) for d in todo]
        for fut in as_completed(futures):
            try:
                fut.result()
            except Exception as e:  # noqa: BLE001
                record_error(e)
    for t in outputs:
        t.join()

    if errors:
        first = errors[0]
        if isinstance(first, FetchError):
            raise first
        raise FetchError(f"fetch failed: {first}") from first


# --- CLI --------------------------------------------------------------------

def _human(n: float | int | None) -> str:
    if n is None:
        return "?"
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1000 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000.0
    return f"{n:.1f} TB"


def _print_plan(pl: Plan) -> None:
    print(f"repo: {pl.repo} @ {pl.revision} (commit {pl.commit})")
    print(f"dest: {pl.dest}")
    print("downloads:")
    for d in pl.downloads:
        h = d.sha256[:12] + "..." if d.sha256 else "no sha256"
        print(f"  {_human(d.size)}  {d.path}  [{h}]")
    if pl.joins:
        print("joins:")
        for j in pl.joins:
            print(f"  {j.path} = {' + '.join(j.parts)}  ({_human(j.size)})")
    print(f"total: {pl.total_bytes} bytes ({_human(pl.total_bytes)})")
    peak = pl.disk_needed
    print(f"peak disk needed: {peak} bytes ({_human(peak)}) + {_human(DISK_HEADROOM)} headroom")


class _CliProgress:
    def __init__(self, pl: Plan, json_out: bool):
        self.pl = pl
        self.json_out = json_out
        self.lock = threading.Lock()
        self.done: dict[str, int] = {}

    def __call__(self, ev: dict) -> None:
        if self.json_out:
            print(json.dumps(ev), flush=True)
            return
        with self.lock:
            if ev["event"] in ("bytes", "verified", "done", "joined"):
                self.done[ev["path"]] = max(self.done.get(ev["path"], 0), ev["done"])
            total_all = self.pl.total_bytes or 0
            cur_all = sum(self.done.values())
            pct = 100.0 * cur_all / total_all if total_all else 100.0
        total = ev.get("total") or 0
        done = ev.get("done") or 0
        rate = ev.get("rate_bps") or 0.0
        if rate > 0 and total > done:
            secs = int((total - done) / rate)
            eta = f"{secs // 3600:02d}:{secs % 3600 // 60:02d}:{secs % 60:02d}"
        else:
            eta = "--:--:--"
        line = (f"[{pct:5.1f}%] {ev['path']} {_human(done)}/{_human(total)} "
                f"{_human(rate)}/s ETA {eta}")
        if ev["event"] != "bytes":
            line += f" [{ev['event']}]"
        if ev.get("error"):
            line += f" {ev['error']}"
        print(line.replace("\n", " "), flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m xolotl_models.fetch",
                                 description="Resumable, part-aware Hugging Face downloader for IndrasMirror models.")
    ap.add_argument("repo", help="HF repo, e.g. IndrasMirror/DeepSeek-V4.1-Flash-1214-XQ-EXL3-Uncensored")
    ap.add_argument("paths", nargs="+", help="repo paths and/or logical part-files (e.g. V41-XQ-EXL3-1214.gguf)")
    ap.add_argument("--dest", required=True, help="destination directory")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--conns-per-file", type=int, default=1, help="parallel Range streams per file")
    ap.add_argument("--keep-parts", action="store_true", help="keep the .part-* files after joining")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and check disk, download nothing")
    ap.add_argument("--json", action="store_true", dest="json_out", help="emit progress as JSON lines")
    args = ap.parse_args(argv)

    try:
        pl = plan(args.repo, args.paths, args.dest, args.revision)
        if args.dry_run:
            _print_plan(pl)
            free = pl.check_disk()
            print(f"disk check ok: {_human(free)} free at {pl.dest}")
            return 0
        pl.check_disk()
    except FetchError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    try:
        fetch(pl, workers=args.workers, conns_per_file=args.conns_per_file,
              progress=_CliProgress(pl, args.json_out), keep_parts=args.keep_parts)
    except FetchError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if not args.json_out:
        print(f"done: {len(pl.downloads)} file(s), {_human(pl.total_bytes)} into {pl.dest}")
    else:
        print(json.dumps({"event": "complete", "path": "", "done": pl.total_bytes, "total": pl.total_bytes,
                          "rate_bps": 0.0}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
