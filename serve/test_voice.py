"""local (Indra's Mirror): the voice sidecar - config defaults, health, and the passthrough forward.

The start/stop idle loop is the same shape as the tested lazy vision; the spawn path needs a real
audio server, so it is exercised here only for the clean-failure case.
"""
import http.server
import json
import os
import socket
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve.voice import VoiceServer, _sweep_idle_voice, start_lazy_voice

ROOT = Path(__file__).resolve().parents[1]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _StubHandler(http.server.BaseHTTPRequestHandler):
    seen = None
    post_entered = None
    post_release = None
    health_ok = True

    def do_GET(self):
        if self.path == "/health" and type(self).health_ok:
            self._send(200, b"ok", "text/plain")
        else:
            self._send(404, b"{}", "application/json")

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(n)
        _StubHandler.seen = (self.path, self.headers.get("Content-Type"), body)
        if type(self).post_entered is not None:
            type(self).post_entered.set()
        if type(self).post_release is not None:
            type(self).post_release.wait(timeout=5.0)
        self._send(200, json.dumps({"text": "hello world", "bytes": len(body)}).encode(), "application/json")

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


class _FakeEngine:
    def __init__(self, *, elastic=True):
        self.info = {"vram_elastic": elastic}
        self.vram_calls = []

    def vram(self, reserve_mib):
        self.vram_calls.append(reserve_mib)
        return {"expert_slots": 42, "vram_free_mib": reserve_mib or 2048}


class _FakeService:
    def __init__(self, *, elastic=True, loaded=True, asleep=False, vram_reserve=1024):
        self.engine = _FakeEngine(elastic=elastic)
        self.fifo = threading.Lock()
        self.vram_reserve = vram_reserve
        self._loaded = loaded
        self._is_asleep = asleep

    def loaded(self):
        return self._loaded

    def _asleep(self):
        return self._is_asleep


class VoiceServerTest(unittest.TestCase):
    def setUp(self):
        _StubHandler.seen = None
        _StubHandler.post_entered = None
        _StubHandler.post_release = None
        _StubHandler.health_ok = True
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _StubHandler)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def test_config_defaults(self):
        v = VoiceServer("asr", {"cmd": "/bin/true"})
        self.assertEqual(v.port, 5110)
        self.assertEqual(v.reserve_mib, 1800)
        self.assertEqual(v.base_url, "http://127.0.0.1:5110")
        self.assertFalse(v.alive())          # not started
        v.stop()                             # safe when it was never started

    def test_tts_default_port(self):
        self.assertEqual(VoiceServer("tts", {"cmd": "/bin/true"}).port, 5210)

    def test_forward_passes_the_body_through_and_parses_the_reply(self):
        v = VoiceServer("asr", {"cmd": "/bin/true", "port": self.port})
        self.assertTrue(v._healthy())
        status, out, _ctype = v.forward("/v1/audio/transcriptions", b"RIFFxxxx", "audio/wav")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(out)["text"], "hello world")
        self.assertEqual(_StubHandler.seen, ("/v1/audio/transcriptions", "audio/wav", b"RIFFxxxx"))

    def test_ensure_fails_cleanly_when_the_command_is_missing(self):
        v = VoiceServer("asr", {"cmd": "/nonexistent/definitely-not-here", "port": self.port,
                                "start_timeout_s": 2})
        with self.assertRaises(RuntimeError):
            v.ensure()
        self.assertFalse(v.alive())

    def test_ensure_counts_the_start_as_use(self):
        # the idle loop stops a child once time.time() - last_used >= idle_s; before this, last_used stayed 0
        # until the caller touched it AFTER ensure(), so a tick during a slow start killed the first request
        v = VoiceServer("asr", {"cmd": sys.executable, "args": ["-c", "import time; time.sleep(30)"],
                                "port": self.port, "start_timeout_s": 5})
        self.addCleanup(v.stop)
        v.ensure()                               # the stub answers /health, so this returns at once
        self.assertTrue(v.alive())
        self.assertLess(time.time() - v.last_used, 5.0)

    def test_ensure_does_not_deadlock_when_child_exits_during_startup(self):
        v = VoiceServer("asr", {"cmd": sys.executable, "args": ["-c", "import sys; sys.exit(1)"],
                                "port": _free_port(), "start_timeout_s": 3})
        done = threading.Event()
        err = []

        def run():
            try:
                v.ensure()
            except Exception as e:
                err.append(e)
            finally:
                done.set()

        threading.Thread(target=run, daemon=True).start()
        self.assertTrue(done.wait(timeout=3.0), "ensure() deadlocked when the child exited during startup")
        self.assertEqual(len(err), 1)
        self.assertIsInstance(err[0], RuntimeError)
        self.assertIn("exited during startup", str(err[0]))
        self.assertFalse(v.alive())
        # lock must be released so shutdown stop() and retries do not hang
        v.stop()

    def test_ensure_does_not_deadlock_on_health_timeout_and_terminates_child(self):
        spawned = []

        class _SpyVoice(VoiceServer):
            def _wait_healthy(self):
                spawned.append(self.proc)
                return super()._wait_healthy()

        v = _SpyVoice("asr", {"cmd": sys.executable, "args": ["-c", "import time; time.sleep(30)"],
                              "port": _free_port(), "start_timeout_s": 0.3})
        self.addCleanup(v.stop)
        done = threading.Event()
        err = []

        def run():
            try:
                v.ensure()
            except Exception as e:
                err.append(e)
            finally:
                done.set()

        threading.Thread(target=run, daemon=True).start()
        self.assertTrue(done.wait(timeout=3.0), "ensure() deadlocked on /health timeout")
        self.assertEqual(len(err), 1)
        self.assertIsInstance(err[0], RuntimeError)
        self.assertIn("did not answer", str(err[0]))
        self.assertFalse(v.alive())
        self.assertEqual(len(spawned), 1)
        self.assertIsNotNone(spawned[0])
        self.assertIsNotNone(spawned[0].poll(), "timed-out child process was left running")

    def test_health_and_forward_bypass_http_proxy(self):
        saved = {k: os.environ.get(k) for k in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy", "NO_PROXY", "no_proxy")}

        def restore():
            for k, val in saved.items():
                if val is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = val
        self.addCleanup(restore)

        os.environ["HTTP_PROXY"] = "http://127.0.0.1:1"
        os.environ["http_proxy"] = "http://127.0.0.1:1"
        os.environ.pop("NO_PROXY", None)
        os.environ.pop("no_proxy", None)

        v = VoiceServer("asr", {"cmd": "/bin/true", "port": self.port})
        self.assertTrue(v._healthy())
        status, out, _ctype = v.forward("/v1/audio/transcriptions", b"RIFFproxy", "audio/wav")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(out)["text"], "hello world")

    def test_idle_sweep_protects_in_flight_forward_and_slow_startup(self):
        svc = _FakeService()
        v = VoiceServer("asr", {"cmd": sys.executable, "args": ["-c", "import time; time.sleep(30)"],
                                "port": self.port, "start_timeout_s": 5})
        self.addCleanup(v.stop)
        v.ensure()
        self.assertTrue(v.alive())

        # 1. In-flight forward() must not be killed even if idle_s elapses mid-request.
        entered = threading.Event()
        release = threading.Event()
        _StubHandler.post_entered = entered
        _StubHandler.post_release = release
        box = {}

        def do_forward():
            box["res"] = v.forward("/v1/audio/transcriptions", b"RIFFlong", "audio/wav")

        t = threading.Thread(target=do_forward, daemon=True)
        t.start()
        self.assertTrue(entered.wait(timeout=3.0))
        v.last_used = time.time() - 600.0
        self.assertEqual(_sweep_idle_voice(svc, {"asr": v}, idle_s=1.0), [])
        self.assertTrue(v.alive(), "idle sweep killed child during in-flight forward()")
        release.set()
        t.join(timeout=3.0)
        self.assertEqual(box["res"][0], 200)

        # Once the forward finishes and idle_s elapses, the sweep stops it and regrows cache.
        v.last_used = time.time() - 600.0
        self.assertEqual(_sweep_idle_voice(svc, {"asr": v}, idle_s=1.0), ["asr"])
        self.assertFalse(v.alive())
        self.assertEqual(svc.engine.vram_calls, [svc.vram_reserve])

        # 2. Slow cold start past idle_s must not be killed or block service.fifo.
        _StubHandler.health_ok = False
        _StubHandler.post_entered = None
        _StubHandler.post_release = None
        v2 = VoiceServer("asr", {"cmd": sys.executable, "args": ["-c", "import time; time.sleep(30)"],
                                 "port": self.port, "start_timeout_s": 5})
        self.addCleanup(v2.stop)
        started = threading.Event()

        def do_ensure():
            v2.ensure()
            started.set()

        t2 = threading.Thread(target=do_ensure, daemon=True)
        t2.start()
        deadline = time.time() + 3.0
        while not v2.alive() and time.time() < deadline:
            time.sleep(0.02)
        self.assertTrue(v2.alive())
        v2.last_used = time.time() - 600.0
        self.assertEqual(_sweep_idle_voice(svc, {"asr": v2}, idle_s=1.0), [])
        self.assertTrue(v2.alive(), "idle sweep killed child during cold start")
        _StubHandler.health_ok = True
        self.assertTrue(started.wait(timeout=3.0))
        self.assertTrue(v2.alive())

    def test_start_lazy_voice_dynamic_elastic_fifo_guard_and_multi_server_regrow(self):
        # Engine starts non-elastic (or unloaded); elastic becomes True later.
        svc = _FakeService(elastic=False, vram_reserve=1024)
        asr = VoiceServer("asr", {"cmd": sys.executable, "args": ["-c", "import time; time.sleep(30)"],
                                  "port": self.port, "start_timeout_s": 5, "lazy_reserve_mib": 1800})
        tts = VoiceServer("tts", {"cmd": sys.executable, "args": ["-c", "import time; time.sleep(30)"],
                                  "port": self.port, "start_timeout_s": 5, "lazy_reserve_mib": 1500})
        self.addCleanup(asr.stop)
        self.addCleanup(tts.stop)

        servers = {"asr": asr, "tts": tts}
        start_lazy_voice(svc, servers, idle_s=10.0, start_thread=False)

        # Still non-elastic -> make_room does not call engine.vram().
        asr.on_start()
        self.assertEqual(svc.engine.vram_calls, [])

        # Dynamic flip to elastic=True -> while FIFO is held by an active LLM turn, make_room skips safely.
        svc.engine.info["vram_elastic"] = True
        with svc.fifo:
            asr.on_start()
        self.assertEqual(svc.engine.vram_calls, [])

        # With FIFO free, ensure() shrinks VRAM to reserve_mib.
        asr.ensure()
        tts.ensure()
        self.assertEqual(svc.engine.vram_calls, [1800, 1500])

        # Stopping idle ASR while TTS is still alive must NOT regrow cache back to vram_reserve yet.
        asr.last_used = time.time() - 600.0
        tts.last_used = time.time()
        self.assertEqual(_sweep_idle_voice(svc, servers, idle_s=10.0), ["asr"])
        self.assertFalse(asr.alive())
        self.assertTrue(tts.alive())
        self.assertEqual(svc.engine.vram_calls, [1800, 1500])

        # Once TTS also goes idle and stops, no voice sidecar remains -> regrow to vram_reserve.
        tts.last_used = time.time() - 600.0
        self.assertEqual(_sweep_idle_voice(svc, servers, idle_s=10.0), ["tts"])
        self.assertFalse(tts.alive())
        self.assertEqual(svc.engine.vram_calls, [1800, 1500, 1024])

    def test_audio_route_returns_502_json_when_forward_fails(self):
        from serve.frontend import ChatTemplate
        from serve.server import ByteTokenizer, MockEngine, Service, serve

        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        dead_port = _free_port()

        class _UnreachableVoice(VoiceServer):
            def ensure(self):
                return self.base_url

        svc.voice_servers = {"asr": _UnreachableVoice("asr", {"cmd": "/bin/true", "port": dead_port})}
        api_srv = serve(svc, port=0)
        api_port = api_srv.server_address[1]
        self.addCleanup(api_srv.server_close)
        self.addCleanup(api_srv.shutdown)

        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request(
            f"http://127.0.0.1:{api_port}/v1/audio/transcriptions",
            data=b"RIFFbad",
            headers={"Content-Type": "audio/wav"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            opener.open(req, timeout=5)
        try:
            self.assertEqual(ctx.exception.code, 502)
            body = json.loads(ctx.exception.read().decode())
            self.assertEqual(body["error"]["type"], "server_error")
            self.assertIn("asr server request failed", body["error"]["message"])
        finally:
            ctx.exception.close()

        # Startup crash returns 503 JSON promptly instead of deadlocking the HTTP worker.
        svc.voice_servers["tts"] = VoiceServer(
            "tts", {"cmd": sys.executable, "args": ["-c", "import sys; sys.exit(1)"],
                    "port": _free_port(), "start_timeout_s": 3})
        req2 = urllib.request.Request(
            f"http://127.0.0.1:{api_port}/v1/audio/speech",
            data=b'{"input":"hi"}',
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx2:
            opener.open(req2, timeout=5)
        try:
            self.assertEqual(ctx2.exception.code, 503)
            body2 = json.loads(ctx2.exception.read().decode())
            self.assertEqual(body2["error"]["type"], "server_error")
            self.assertIn("exited during startup", body2["error"]["message"])
        finally:
            ctx2.exception.close()


if __name__ == "__main__":
    unittest.main()
