"""Tests for xolotl_models.fetch against a local threaded HTTP server (Range, redirect hop, stall injection, corrupt
bytes).  Nothing here touches the real network or downloads model weights."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
import tempfile
import threading
import time
import unittest
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from xolotl_models import fetch


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_handler(state: "FakeHF"):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # keep test output clean
            pass

        def _send(self, code: int, body: bytes, headers: dict | None = None) -> None:
            self.send_response(code)
            hdrs = {"Content-Length": str(len(body))}
            if headers:
                hdrs.update(headers)
            for k, v in hdrs.items():
                self.send_header(k, v)
            self.end_headers()
            try:
                self.wfile.write(body)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True

        def do_GET(self):
            parsed = urllib.parse.urlsplit(self.path)
            path = urllib.parse.unquote(parsed.path)
            with state.lock:
                state.requests.append({
                    "host": self.headers.get("Host", ""),
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                })
            api_prefix = f"/api/models/{state.repo}/revision/"
            if path.startswith(api_prefix):
                body = json.dumps({"sha": state.commit, "siblings": state.siblings}).encode()
                self._send(200, body, {"Content-Type": "application/json"})
                return
            resolve_prefix = f"/{state.repo}/resolve/{state.commit}/"
            if path.startswith(resolve_prefix):
                rel = path[len(resolve_prefix):]
                if rel in state.redirect:
                    loc = f"http://localhost:{state.port}/cdn/{urllib.parse.quote(rel)}"
                    self._send(302, b"", {"Location": loc})
                    return
                self._serve_file(rel)
                return
            if path.startswith("/cdn/"):
                self._serve_file(path[len("/cdn/"):])
                return
            self._send(404, b"not found")

        def _serve_file(self, rel: str) -> None:
            data = state.files.get(rel)
            if data is None:
                self._send(404, b"not found")
                return
            rng = self.headers.get("Range")
            start, end, status = 0, len(data) - 1, 200
            headers = {"Accept-Ranges": "bytes"}
            if rng and rng.startswith("bytes="):
                s, _, e = rng[len("bytes="):].partition("-")
                start = int(s) if s else 0
                end = int(e) if e else len(data) - 1
                end = min(end, len(data) - 1)
                if start >= len(data):
                    self._send(416, b"", {"Content-Range": f"bytes */{len(data)}"})
                    return
                status = 206
                headers["Content-Range"] = f"bytes {start}-{end}/{len(data)}"
            body = data[start:end + 1]
            with state.lock:
                corrupt = state.corrupts.get(rel, 0)
                if corrupt > 0:
                    state.corrupts[rel] = corrupt - 1
                stall = state.stalls.get(rel, 0)
                if stall > 0:
                    state.stalls[rel] = stall - 1
            if corrupt:
                body = bytes(b ^ 0xFF for b in body)
            headers["Content-Length"] = str(len(body))
            self.send_response(status)
            for k, v in headers.items():
                self.send_header(k, v)
            self.end_headers()
            try:
                if stall and len(body) > 1:
                    half = body[:max(1, len(body) // 2)]
                    self.wfile.write(half)
                    self.wfile.flush()
                    time.sleep(state.stall_secs)
                    self.close_connection = True
                    return
                self.wfile.write(body)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True

    return Handler


class FakeHF:
    def __init__(self, repo: str = "IndrasMirror/Test", commit: str = "abc123"):
        self.repo = repo
        self.commit = commit
        self.files: dict[str, bytes] = {}
        self.siblings: list[dict] = []
        self.redirect: set[str] = set()
        self.stalls: dict[str, int] = {}
        self.corrupts: dict[str, int] = {}
        self.stall_secs = 4.0
        self.requests: list[dict] = []
        self.lock = threading.Lock()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(self))
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._thread.start()

    def add(self, path: str, data: bytes, lfs: bool = True) -> None:
        self.files[path] = data
        entry = {"rfilename": path, "size": len(data)}
        if lfs:
            entry["lfs"] = {"sha256": _sha(data)}
        self.siblings.append(entry)

    def requests_for(self, path: str) -> list[dict]:
        with self.lock:
            return [r for r in self.requests if path in urllib.parse.unquote(r["path"])]

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


class FetchTestBase(unittest.TestCase):
    def setUp(self):
        self._orig_hf = fetch.HF
        self._orig_env = os.environ.get("HF_TOKEN")
        os.environ.pop("HF_TOKEN", None)
        self.tmp = Path(tempfile.mkdtemp(prefix="xfetch-test-"))
        self.dest = self.tmp / "dest"
        self.fake = FakeHF()
        fetch.HF = self.fake.base

    def tearDown(self):
        fetch.HF = self._orig_hf
        if self._orig_env is not None:
            os.environ["HF_TOKEN"] = self._orig_env
        else:
            os.environ.pop("HF_TOKEN", None)
        self.fake.close()
        shutil.rmtree(self.tmp, ignore_errors=True)


class TestRepoFilesAndPlan(FetchTestBase):
    def test_repo_files_metadata(self):
        self.fake.add("a.bin", b"x" * 10, lfs=True)
        self.fake.add("small.txt", b"hi", lfs=False)
        commit, files = fetch.repo_files(self.fake.repo)
        self.assertEqual(commit, self.fake.commit)
        self.assertEqual(files["a.bin"], {"size": 10, "sha256": _sha(b"x" * 10)})
        self.assertEqual(files["small.txt"], {"size": 2, "sha256": None})

    def test_plan_expands_logical_parts_and_reads_sha256sums(self):
        self.fake.add("m.gguf.part-01-of-03", b"A" * 100)
        self.fake.add("m.gguf.part-02-of-03", b"B" * 100)
        self.fake.add("m.gguf.part-03-of-03", b"C" * 50)
        whole = b"A" * 100 + b"B" * 100 + b"C" * 50
        sums = "\n".join([
            f"{_sha(b'A' * 100)}  m.gguf.part-01-of-03",
            f"{_sha(b'B' * 100)}  m.gguf.part-02-of-03",
            f"{_sha(b'C' * 50)}  m.gguf.part-03-of-03",
            f"{_sha(whole)}  m.gguf",
        ]) + "\n"
        self.fake.add("SHA256SUMS", sums.encode(), lfs=False)
        pl = fetch.plan(self.fake.repo, ["m.gguf"], self.dest)
        self.assertEqual([d.path for d in pl.downloads],
                         ["m.gguf.part-01-of-03", "m.gguf.part-02-of-03", "m.gguf.part-03-of-03"])
        self.assertTrue(all(d.url.startswith(f"{self.fake.base}/{self.fake.repo}/resolve/{self.fake.commit}/")
                            for d in pl.downloads))
        self.assertEqual(len(pl.joins), 1)
        j = pl.joins[0]
        self.assertEqual(j.path, "m.gguf")
        self.assertEqual(j.size, 250)
        self.assertEqual(j.sha256, _sha(whole))
        self.assertEqual(pl.total_bytes, 250)
        self.assertEqual(pl.disk_needed, 250 + 100)  # all parts + largest part transient duplicate on append

    def test_plan_missing_file_raises(self):
        self.fake.add("a.bin", b"x")
        with self.assertRaises(fetch.NotFoundError):
            fetch.plan(self.fake.repo, ["nope.bin"], self.dest)


class TestFetch(FetchTestBase):
    def test_plain_file(self):
        data = b"hello world\n" * 1000
        self.fake.add("hello.txt", data)
        pl = fetch.plan(self.fake.repo, ["hello.txt"], self.dest)
        events = []
        fetch.fetch(pl, progress=events.append)
        self.assertEqual((self.dest / "hello.txt").read_bytes(), data)
        self.assertFalse((self.dest / "hello.txt.incomplete").exists())
        kinds = [e["event"] for e in events if e["path"] == "hello.txt"]
        self.assertIn("start", kinds)
        self.assertIn("verified", kinds)
        self.assertEqual(kinds[-1], "done")
        session = json.loads((self.dest / ".xolotl-fetch.json").read_text())
        self.assertEqual(session["hello.txt"]["size"], len(data))
        self.assertEqual(session["hello.txt"]["sha256"], _sha(data))

    def test_empty_file(self):
        self.fake.add("empty.bin", b"")
        pl = fetch.plan(self.fake.repo, ["empty.bin"], self.dest)
        fetch.fetch(pl)
        self.assertEqual((self.dest / "empty.bin").read_bytes(), b"")

    def test_resume_from_truncated_incomplete(self):
        data = bytes((i * 7 + 3) % 256 for i in range(300_000))
        self.fake.add("data.bin", data)
        self.dest.mkdir(parents=True)
        (self.dest / "data.bin.incomplete").write_bytes(data[:100_000])
        pl = fetch.plan(self.fake.repo, ["data.bin"], self.dest)
        fetch.fetch(pl)
        self.assertEqual((self.dest / "data.bin").read_bytes(), data)
        ranges = [r["headers"].get("range") for r in self.fake.requests_for("data.bin")]
        self.assertIn("bytes=100000-", ranges)

    def test_monkeypatch_base_url_is_used(self):
        self.fake.add("a.bin", b"abc")
        pl = fetch.plan(self.fake.repo, ["a.bin"], self.dest)
        fetch.fetch(pl)
        self.assertTrue(self.fake.requests_for("a.bin"))

    def test_parts_progressive_join_with_sha256sums(self):
        p1, p2, p3 = b"1" * 40_000, b"2" * 40_000, b"3" * 20_000
        self.fake.add("m.gguf.part-01-of-03", p1)
        self.fake.add("m.gguf.part-02-of-03", p2)
        self.fake.add("m.gguf.part-03-of-03", p3)
        whole = p1 + p2 + p3
        sums = "\n".join([
            f"{_sha(p1)}  m.gguf.part-01-of-03",
            f"{_sha(p2)}  m.gguf.part-02-of-03",
            f"{_sha(p3)}  m.gguf.part-03-of-03",
            f"{_sha(whole)}  m.gguf",
        ]).encode()
        self.fake.add("SHA256SUMS", sums, lfs=False)
        pl = fetch.plan(self.fake.repo, ["m.gguf"], self.dest)
        events = []
        fetch.fetch(pl, workers=2, progress=events.append)
        self.assertEqual((self.dest / "m.gguf").read_bytes(), whole)
        for part in ("m.gguf.part-01-of-03", "m.gguf.part-02-of-03", "m.gguf.part-03-of-03"):
            self.assertFalse((self.dest / part).exists(), f"{part} should be deleted after join")
            self.assertIn("verified", [e["event"] for e in events if e["path"] == part])
        self.assertIn("joined", [e["event"] for e in events if e["path"] == "m.gguf"])
        self.assertFalse((self.dest / "m.gguf.incomplete-join").exists())
        session = json.loads((self.dest / ".xolotl-fetch.json").read_text())
        self.assertIn("m.gguf", session)
        self.assertNotIn("m.gguf.part-01-of-03", session)

    def test_keep_parts(self):
        p1, p2 = b"a" * 1000, b"b" * 1000
        self.fake.add("x.bin.part-01-of-02", p1)
        self.fake.add("x.bin.part-02-of-02", p2)
        pl = fetch.plan(self.fake.repo, ["x.bin"], self.dest)
        fetch.fetch(pl, keep_parts=True)
        self.assertEqual((self.dest / "x.bin").read_bytes(), p1 + p2)
        self.assertEqual((self.dest / "x.bin.part-01-of-02").read_bytes(), p1)
        self.assertEqual((self.dest / "x.bin.part-02-of-02").read_bytes(), p2)

    def test_corrupt_part_detected_and_redownloaded(self):
        p1, p2 = b"a" * 5000, b"b" * 5000
        self.fake.add("m.bin.part-01-of-02", p1)
        self.fake.add("m.bin.part-02-of-02", p2)
        self.fake.add("SHA256SUMS", f"{_sha(p1)}  m.bin.part-01-of-02\n{_sha(p2)}  m.bin.part-02-of-02\n".encode(),
                      lfs=False)
        self.fake.corrupts["m.bin.part-02-of-02"] = 1
        pl = fetch.plan(self.fake.repo, ["m.bin"], self.dest)
        fetch.fetch(pl)
        self.assertEqual((self.dest / "m.bin").read_bytes(), p1 + p2)
        self.assertGreaterEqual(len(self.fake.requests_for("m.bin.part-02-of-02")), 2)

    def test_corrupt_part_persistent_fails_with_name(self):
        p1, p2 = b"a" * 5000, b"b" * 5000
        self.fake.add("m.bin.part-01-of-02", p1)
        self.fake.add("m.bin.part-02-of-02", p2)
        self.fake.add("SHA256SUMS", f"{_sha(p1)}  m.bin.part-01-of-02\n{_sha(p2)}  m.bin.part-02-of-02\n".encode(),
                      lfs=False)
        self.fake.corrupts["m.bin.part-02-of-02"] = 100
        pl = fetch.plan(self.fake.repo, ["m.bin"], self.dest)
        with self.assertRaises(fetch.CorruptError) as ctx:
            fetch.fetch(pl)
        self.assertIn("m.bin.part-02-of-02", str(ctx.exception))
        self.assertFalse((self.dest / "m.bin").exists())

    def test_stall_recovered(self):
        data = bytes((i * 13) % 256 for i in range(200_000))
        self.fake.add("big.bin", data)
        self.fake.stalls["big.bin"] = 1
        self.fake.stall_secs = 4.0
        pl = fetch.plan(self.fake.repo, ["big.bin"], self.dest)
        events = []
        t0 = time.monotonic()
        fetch.fetch(pl, stall_s=2, retries=4, progress=events.append)
        elapsed = time.monotonic() - t0
        self.assertEqual((self.dest / "big.bin").read_bytes(), data)
        self.assertIn("retry", [e["event"] for e in events if e["path"] == "big.bin"])
        self.assertLess(elapsed, 3.9)  # recovered by timeout, not by waiting out the server's sleep

    def test_skip_verified_file_without_rehash(self):
        data = b"z" * 50_000
        self.fake.add("once.bin", data)
        pl = fetch.plan(self.fake.repo, ["once.bin"], self.dest)
        fetch.fetch(pl)
        self.assertEqual(len(self.fake.requests_for("once.bin")), 1)

        orig = fetch._sha256_file

        def boom(path):
            raise AssertionError(f"re-hashed verified file {path}")

        fetch._sha256_file = boom
        try:
            events = []
            fetch.fetch(pl, progress=events.append)
        finally:
            fetch._sha256_file = orig
        self.assertEqual(len(self.fake.requests_for("once.bin")), 1)
        self.assertIn("done", [e["event"] for e in events])

        # mtime change invalidates the record -> re-hash (no re-download)
        st = (self.dest / "once.bin").stat()
        os.utime(self.dest / "once.bin", (st.st_atime, st.st_mtime + 100))
        calls = []
        fetch._sha256_file = lambda p: (calls.append(p), orig(p))[1]
        try:
            fetch.fetch(pl)
        finally:
            fetch._sha256_file = orig
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(self.fake.requests_for("once.bin")), 1)

    def test_skip_verified_joined_file_skips_parts(self):
        p1, p2, p3 = b"1" * 20_000, b"2" * 20_000, b"3" * 10_000
        parts = ("m.gguf.part-01-of-03", "m.gguf.part-02-of-03", "m.gguf.part-03-of-03")
        for name, data in zip(parts, (p1, p2, p3)):
            self.fake.add(name, data)
        whole = p1 + p2 + p3
        sums = "\n".join([
            f"{_sha(p1)}  {parts[0]}",
            f"{_sha(p2)}  {parts[1]}",
            f"{_sha(p3)}  {parts[2]}",
            f"{_sha(whole)}  m.gguf",
        ]).encode()
        self.fake.add("SHA256SUMS", sums, lfs=False)
        extra = b"e" * 4_096
        self.fake.add("extra.bin", extra)

        pl = fetch.plan(self.fake.repo, ["m.gguf"], self.dest)
        fetch.fetch(pl, workers=2)
        self.assertEqual((self.dest / "m.gguf").read_bytes(), whole)
        for part in parts:
            self.assertEqual(len(self.fake.requests_for(part)), 1)
            self.assertFalse((self.dest / part).exists())

        # Re-run must skip all parts without re-hashing or recreating orphan part files.
        orig = fetch._sha256_file

        def boom(path):
            raise AssertionError(f"re-hashed verified joined file {path}")

        fetch._sha256_file = boom
        try:
            events = []
            fetch.fetch(pl, progress=events.append)
        finally:
            fetch._sha256_file = orig
        for part in parts:
            self.assertEqual(len(self.fake.requests_for(part)), 1, f"{part} should not be re-downloaded")
            self.assertFalse((self.dest / part).exists(), f"{part} should not be left orphaned")
        self.assertIn("done", [e["event"] for e in events if e["path"] == "m.gguf"])
        session = json.loads((self.dest / ".xolotl-fetch.json").read_text())
        self.assertIn("m.gguf", session)
        for part in parts:
            self.assertNotIn(part, session)

        # mtime change invalidates the session record -> re-hash joined file once, still skip parts,
        # while downloading any remaining files in the plan.
        st = (self.dest / "m.gguf").stat()
        os.utime(self.dest / "m.gguf", (st.st_atime, st.st_mtime + 100))
        pl2 = fetch.plan(self.fake.repo, ["m.gguf", "extra.bin"], self.dest)
        calls = []
        fetch._sha256_file = lambda p: (calls.append(p), orig(p))[1]
        try:
            fetch.fetch(pl2)
        finally:
            fetch._sha256_file = orig
        self.assertEqual(calls, [self.dest / "m.gguf"])
        for part in parts:
            self.assertEqual(len(self.fake.requests_for(part)), 1)
            self.assertFalse((self.dest / part).exists())
        self.assertEqual((self.dest / "extra.bin").read_bytes(), extra)

    def test_corrupt_joined_file_redownloads_parts(self):
        p1, p2 = b"a" * 5_000, b"b" * 5_000
        parts = ("c.gguf.part-01-of-02", "c.gguf.part-02-of-02")
        for name, data in zip(parts, (p1, p2)):
            self.fake.add(name, data)
        whole = p1 + p2
        sums = f"{_sha(p1)}  {parts[0]}\n{_sha(p2)}  {parts[1]}\n{_sha(whole)}  c.gguf\n".encode()
        self.fake.add("SHA256SUMS", sums, lfs=False)

        pl = fetch.plan(self.fake.repo, ["c.gguf"], self.dest)
        fetch.fetch(pl)
        self.assertEqual((self.dest / "c.gguf").read_bytes(), whole)

        # Corrupt the joined file (same length, different content and mtime) -> must re-download and rejoin.
        bad = bytearray(whole)
        bad[0] ^= 0xFF
        target = self.dest / "c.gguf"
        st = target.stat()
        target.write_bytes(bytes(bad))
        os.utime(target, (st.st_atime, st.st_mtime + 100))

        fetch.fetch(pl)
        self.assertEqual(target.read_bytes(), whole)
        for part in parts:
            self.assertEqual(len(self.fake.requests_for(part)), 2)
            self.assertFalse((self.dest / part).exists())

    def test_disk_for_verified_download_and_new_file(self):
        self.fake.add("model.bin", b"m" * 1000)
        self.fake.add("extra.bin", b"e" * 40)
        fetch.fetch(fetch.plan(self.fake.repo, ["model.bin"], self.dest))
        pl = fetch.plan(self.fake.repo, ["model.bin", "extra.bin"], self.dest)
        self.assertEqual(pl.total_bytes, 1040)
        with patch.object(fetch, "_disk_free", return_value=fetch.DISK_HEADROOM + 40):
            pl.check_disk()
        with patch.object(fetch, "_disk_free", return_value=fetch.DISK_HEADROOM + 39):
            with self.assertRaises(fetch.DiskError):
                pl.check_disk()

        # A changed remote digest must reserve space even if the local size still matches.
        pl.downloads[0].sha256 = _sha(b"x" * 1000)
        self.assertEqual(pl.disk_needed, 1040)
        self.assertEqual((self.dest / "model.bin").read_bytes(), b"m" * 1000)

    def test_disk_for_verified_join(self):
        self.fake.add("m.gguf.part-01-of-02", b"a" * 100)
        self.fake.add("m.gguf.part-02-of-02", b"b" * 50)
        pl = fetch.plan(self.fake.repo, ["m.gguf"], self.dest)
        self.assertEqual(pl.disk_needed, 250)
        fetch.fetch(pl)
        self.assertEqual(pl.disk_needed, 0)

        # An out-of-date record still needs the full join budget. Planning is read-only.
        model = self.dest / "m.gguf"
        st = model.stat()
        os.utime(model, (st.st_atime, st.st_mtime + 100))
        with patch.object(fetch, "_sha256_file", side_effect=AssertionError("hashed during disk check")):
            self.assertEqual(pl.disk_needed, 250)
        self.assertEqual(model.stat().st_size, 150)

    def test_disk_for_sequential_plans(self):
        self.fake.add("m.gguf.part-01-of-02", b"a" * 100)
        self.fake.add("m.gguf.part-02-of-02", b"b" * 50)
        self.fake.add("extra.bin", b"e" * 80)
        model = fetch.plan(self.fake.repo, ["m.gguf"], self.dest)
        extra = fetch.plan(self.fake.repo, ["extra.bin"], self.dest / "extras")

        # The join peaks at 250 and leaves 150 behind. Both fit only if the join runs first.
        free = fetch.DISK_HEADROOM + 250
        with patch.object(fetch, "_disk_free", return_value=free):
            self.assertEqual(fetch.check_disk_for_plans([model, extra]), 250)
            with self.assertRaises(fetch.DiskError):
                fetch.check_disk_for_plans([extra, model])

        # A separately mounted extras folder has its own budget.
        with patch.object(fetch, "_disk_space", side_effect=[(1, fetch.DISK_HEADROOM + 80), (2, free)]):
            self.assertEqual(fetch.check_disk_for_plans([extra, model]), 330)

        fetch.fetch(model)
        with patch.object(fetch, "_disk_free", return_value=fetch.DISK_HEADROOM + 80):
            self.assertEqual(fetch.check_disk_for_plans([model, extra]), 80)

    def test_dry_run_disk_check_failure(self):
        self.fake.add("big.bin", b"x" * 10_000)
        pl = fetch.plan(self.fake.repo, ["big.bin"], self.dest)
        orig_free = fetch._disk_free
        fetch._disk_free = lambda p: 1024
        try:
            with self.assertRaises(fetch.DiskError) as ctx:
                pl.check_disk()
            self.assertIn("not enough disk space", str(ctx.exception))
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc = fetch.main([self.fake.repo, "big.bin", "--dest", str(self.dest), "--dry-run"])
            self.assertEqual(rc, 1)
            fetch._disk_free = lambda p: 10 ** 15
            with contextlib.redirect_stdout(io.StringIO()):
                rc = fetch.main([self.fake.repo, "big.bin", "--dest", str(self.dest), "--dry-run"])
            self.assertEqual(rc, 0)
        finally:
            fetch._disk_free = orig_free
        # dry-run must not have created any files
        self.assertFalse((self.dest / "big.bin").exists())

    def test_token_not_forwarded_across_redirect_and_range_kept(self):
        token = "hf_secrettoken123"
        os.environ["HF_TOKEN"] = token
        data = bytes((i * 11) % 256 for i in range(60_000))
        self.fake.add("secret.txt", data)
        self.fake.redirect.add("secret.txt")
        self.dest.mkdir(parents=True)
        (self.dest / "secret.txt.incomplete").write_bytes(data[:20_000])
        pl = fetch.plan(self.fake.repo, ["secret.txt"], self.dest)
        fetch.fetch(pl)
        self.assertEqual((self.dest / "secret.txt").read_bytes(), data)
        reqs = self.fake.requests_for("secret.txt")
        resolvers = [r for r in reqs if "/resolve/" in r["path"]]
        cdns = [r for r in reqs if r["path"].startswith("/cdn/")]
        self.assertTrue(resolvers and cdns)
        self.assertTrue(all(r["headers"].get("authorization") == f"Bearer {token}" for r in resolvers))
        self.assertTrue(all(r["host"].startswith("localhost") for r in cdns))
        self.assertTrue(all("authorization" not in r["headers"] for r in cdns))
        self.assertEqual(cdns[0]["headers"].get("range"), "bytes=20000-")
        api = [r for r in self.fake.requests if "/api/models/" in r["path"]]
        self.assertEqual(api[0]["headers"].get("authorization"), f"Bearer {token}")

    def test_conns_per_file(self):
        data = bytes((i * 17) % 256 for i in range(120_000))
        self.fake.add("multi.bin", data)
        pl = fetch.plan(self.fake.repo, ["multi.bin"], self.dest)
        fetch.fetch(pl, conns_per_file=3)
        self.assertEqual((self.dest / "multi.bin").read_bytes(), data)
        self.assertGreaterEqual(len(self.fake.requests_for("multi.bin")), 3)


if __name__ == "__main__":
    unittest.main()
