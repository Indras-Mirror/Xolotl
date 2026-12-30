"""/v1/live: the live conversation's part of the server against an engine that only answers what it was told (no GPU)."""
import base64
import json
import os
import re
import socket
import struct
import sys
import textwrap
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from serve.engine.process import ProcessEngine
from serve.handler import make_handler
from serve.omni import talk
from serve.router import Router
from serve.service import Service

ROOT = Path(__file__).resolve().parents[2]
FAKE = textwrap.dedent("""
    import base64, json, sys
    say = lambda **m: print("LIVE j " + json.dumps(m), flush=True)
    print("INFO batch_slots=1 live_context=8192 live_rate=24000 live_sees=1")
    print("READY 4096 stop", flush=True)
    for line in sys.stdin:
        f = line.split()
        if f[:1] == ["QUIT"]:
            break
        if f[:1] != ["LIVE"]:
            continue
        kind, body = f[1], base64.b64decode(f[2]) if len(f) > 2 else b""
        if kind == "o":
            say(event="open", position=1, got=body.decode())
        elif kind == "a":
            say(event="second", text="h\u00e9", got=len(body)); print("LIVE s " + base64.b64encode(body[:8]).decode(), flush=True)
        elif kind == "t" and body.startswith(b"note\\ncall "):
            say(event="call", id="call_1", text=body.decode()[10:])
        elif kind == "t" and body == b"note\\nfull":
            say(event="error", text="the conversation is full: 2507 of 2560 positions")
        elif kind == "t" and body == b"note\\ndie":
            break
        else:
            say(event="got", kind=kind, size=len(body), text=body.decode("latin-1") if kind == "t" else "")
""")


class Page:
    """A browser's half of the socket."""

    def __init__(self, port, path="/v1/live", **headers):
        self.s = socket.create_connection(("127.0.0.1", port), 10)
        h = {"Host": f"127.0.0.1:{port}", "Upgrade": "websocket", "Connection": "Upgrade", "Sec-WebSocket-Key": base64.b64encode(b"k" * 16).decode(), **headers}
        self.s.sendall((f"GET {path} HTTP/1.1\r\n" + "".join(f"{k}: {v}\r\n" for k, v in h.items()) + "\r\n").encode())
        self.f = self.s.makefile("rb")
        self.status = int(self.f.readline().split()[1])
        while self.f.readline().strip():
            pass

    def send(self, data, kind=None, last=True):
        body = data.encode() if isinstance(data, str) else data
        kind = (1 if isinstance(data, str) else 2) if kind is None else kind
        n, mask = len(body), b"\x01\x02\x03\x04"
        head = bytes([kind | (128 if last else 0)]) + (bytes([128 | n]) if n < 126 else b"\xfe" + struct.pack(">H", n) if n < 65536 else b"\xff" + struct.pack(">Q", n))
        self.s.sendall(head + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(body)))

    def receive(self):
        kind, n = self.f.read(2)
        n = struct.unpack(">H", self.f.read(2))[0] if n == 126 else n
        data = self.f.read(n)
        return json.loads(data) if kind & 15 == 1 else (kind & 15, data) if kind & 15 != 2 else data

    def close(self):
        self.f.close()
        self.s.close()


@pytest.fixture
def server(tmp_path):
    if os.name == "nt":                                 # Windows starts no script by its #! line
        (tmp_path / "engine.py").write_text(FAKE, encoding="utf-8")
        engine = tmp_path / "engine.cmd"
        engine.write_text(f'@"{sys.executable}" -X utf8 "%~dp0engine.py" %*\n')
    else:
        engine = tmp_path / "engine"
        engine.write_text(f"#!{sys.executable}\n{FAKE}")
        engine.chmod(0o755)
    for name in ("voice-en", "voice-zh"):
        (tmp_path / f"{name}.safetensors").write_text("x")
    started = []

    def start(key="", live=True):
        e = ProcessEngine(str(engine), ["--live-voice", str(tmp_path / "voice-en.safetensors")] if live else [])
        router = Router([Service(e, None, None)])
        router.shared.api_key = key
        s = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(router))
        s.daemon_threads = True
        threading.Thread(target=s.serve_forever, daemon=True).start()
        started.append((s, e))
        return s.server_address[1]

    yield start
    for s, e in started:
        s.shutdown()
        s.server_close()
        e.close()


def test_a_conversation(server):
    p = Page(server())
    assert p.status == 101
    state = p.receive()
    assert state["ready"] and state["sees"] and state["context"] == 8192 and state["voices"] == ["en", "zh"]
    p.send(json.dumps({"type": "open", "voice": "zh", "prompt": "Be kind.\nAnd brief.\x1e\f", "seed": 7}))
    first, prompt = p.receive()["got"].split("\n", 1)
    assert re.fullmatch(r"voice=.*voice-zh.safetensors\tseed=7", first)
    assert prompt == "Be kind.\nAnd brief.  "
    sound = struct.pack("<20000f", *range(20000))
    p.send(b"a" + sound)
    assert p.receive() == {"event": "second", "text": "hé", "got": len(sound)}
    assert p.receive() == sound[:8]
    p.send(b"p" + struct.pack("<ii", 2, 1) + bytes(6))
    assert p.receive()["size"] == 14
    p.send('{"type": "inter', last=False)               # a message in two frames, a ping between them
    p.send(b"hello", 9)
    p.send('rupt"}', 0)
    assert p.receive() == (10, b"hello")
    assert p.receive()["kind"] == "i"
    p.close()


def test_a_full_conversation_goes_on_with_the_last_of_its_words(server):
    p = Page(server())
    p.receive()                                               # state
    p.send(json.dumps({"type": "open", "voice": "en", "prompt": "Be kind."}))
    assert p.receive()["got"].endswith("\nBe kind.")
    p.send(b"a" + struct.pack("<1600f", *([0.0] * 1600)))
    assert p.receive()["event"] == "second"
    p.receive()                                               # the reply's sound
    p.send(json.dumps({"type": "note", "text": "full"}))      # the engine reports the context full
    reopened = p.receive()
    assert reopened["event"] == "reopened" and "forgotten" in reopened["text"]
    again = p.receive()
    assert again["event"] == "open"
    assert again["got"].split("\n", 1)[1] == "Be kind." + talk.MEMORY_LEAD + "hé"
    p.close()


def test_the_pitch_ear_tells_a_male_from_a_female_voice_and_a_diariser_event_is_a_queue_line():
    np = pytest.importorskip("numpy")
    from serve.omni import diarize
    t = np.arange(16000, dtype=np.float32) / 16000
    low = diarize.f0_median(np.sin(2 * np.pi * 110 * t).astype(np.float32))
    high = diarize.f0_median(np.sin(2 * np.pi * 230 * t).astype(np.float32))
    assert diarize.gender_of(low) == "male" and diarize.gender_of(high) == "female" and diarize.gender_of(0.0) == "?"
    line = diarize.event_line({"event": "speaker", "gender": "female", "text": "hi"})
    assert line.startswith("LIVE j ") and json.loads(line[7:])["event"] == "speaker"


def test_diarise_is_asked_for_in_the_open_message(server, monkeypatch):
    made = []

    class FakeDiar:
        def __init__(self, emit):
            made.append(self)
            self.emit, self.fed = emit, 0

        def feed(self, pcm):
            self.fed += len(pcm)

        def stop(self):
            pass

    monkeypatch.setattr(talk, "Diariser", FakeDiar)
    p = Page(server())
    p.receive()
    p.send(json.dumps({"type": "open", "voice": "en"}))
    first, _prompt = p.receive()["got"].split("\n", 1)
    assert not made and "diarise=" not in first                     # not asked: none is made
    p.send(json.dumps({"type": "open", "voice": "en", "diarise": True}))
    first, _prompt = p.receive()["got"].split("\n", 1)
    assert made and "diarise=" not in first                         # asked: one is made, and it is not an engine option
    p.send(b"a" + struct.pack("<1600f", *([0.0] * 1600)))
    events = []
    while not any(isinstance(e, dict) and e.get("event") == "second" for e in events):   # the sound has gone to the diariser first
        events.append(p.receive())
    assert made[0].fed == 6400
    made[0].emit({"event": "speaker", "gender": "male", "text": "hello"})
    while not any(isinstance(e, dict) and e.get("event") == "speaker" for e in events):
        events.append(p.receive())
    p.close()


def test_the_live_diariser_sends_a_turn_once_across_overlapping_looks(monkeypatch):
    from serve.omni import diarize

    def turn(a, b, spk, text):
        return {"start": a, "end": b, "speaker": spk, "gender": "male" if spk == "SPEAKER_00" else "female",
                "pitch": 100.0, "text": text, "overlap": False}

    calls = []

    class Fake(diarize.Diariser):
        def _load(self):
            self.ready = True

        def _look(self, tail):
            calls.append(len(tail))
            first = [turn(0.0, 4.0, "SPEAKER_00", "hello there")]
            return first if len(calls) == 1 else first + [turn(4.4, 7.5, "SPEAKER_01", "hi back")]

    got = []
    d = Fake(got.append)
    sec = bytes(16000 * 4)                          # one second of silence as float32 bytes
    d.feed(sec * 6)                                 # a look every 6 s of sound
    d.feed(sec * 6)
    for _ in range(200):
        if len(got) >= 2:
            break
        time.sleep(0.01)
    d.stop()
    assert [e["text"] for e in got] == ["hello there", "hi back"]    # the second look's repeat is not sent again
    assert got[1]["gender"] == "female" and got[1]["start"] == 4.4


TOOLS = [{"type": "function", "function": {"name": "quetza", "description": "Hand over work.", "parameters": {
    "type": "object", "properties": {"task": {"type": "string"}, "times": {"type": "integer"}}, "required": ["task"]}}}]


def test_tools(server):
    p = Page(server())
    p.receive()
    p.send(json.dumps({"type": "open", "agent": True, "task": "Help Mal.", "tools": TOOLS}))
    first, prompt = p.receive()["got"].split("\n", 1)
    assert first.endswith("\tagent=1")
    before, behind = prompt.split("\f")
    assert before == talk.agent_prefix(True) and "user_video_slot" in before
    task, given, tools, rules = behind.split("\x1e")
    assert task == "Help Mal." and given.endswith("tags:\n") and json.loads(tools[len("<tools>"):-len("</tools>\n")]) == TOOLS and "CDATA" in rules
    p.send(json.dumps({"type": "note", "text": 'call <function name="quetza"><param name="task"><![CDATA[a < b]]></param><param name="times">2</param></function>'}))
    m = p.receive()
    assert (m["event"], m["id"], m["name"], m["arguments"]) == ("call", "call_1", "quetza", {"task": "a < b", "times": 2})
    p.send(json.dumps({"type": "tool", "id": "call_1", "status": "started"}))
    assert p.receive()["text"] == "started call_1\n"
    p.send(json.dumps({"type": "tool", "id": "call_1", "status": "result", "text": "done"}))
    assert p.receive()["text"] == "result call_1\ndone"
    p.send(json.dumps({"type": "note", "text": 'call <function name="other"></function>'}))
    got = [p.receive(), p.receive()]                    # the client is told, and the model gets it as the call's result
    assert {m["event"] for m in got} == {"refused", "got"}
    assert any(m["text"].startswith("result call_1\nerror: there is no function other") for m in got)
    p.close()


@pytest.mark.parametrize("call", ["<function", "<function/>", '<function name="quetza"></function>', '<function name="quetza"><param name="x">1</param></function>',
                                  '<!DOCTYPE a [<!ENTITY b "c">]><function name="quetza"/>'])
def test_a_call_that_is_none(call):
    with pytest.raises(ValueError):
        talk.read_call(call, talk.checked_tools(TOOLS))


@pytest.mark.parametrize("bad", ['{"type": "open", "voice": "fr"}', '{"type": "open", "voice": ["en"]}', '{"type": "open", "temperature": 9}', '{"type": "open", "seed": "x"}',
                                 '{"type": "open", "tools": [{}]}', '{"type": "tool", "id": "call_1\\nx", "status": "result"}', '{"type": "note"}', "[]", "{",
                                 b"p" + struct.pack("<ii", 2, 2) + b"x", b"a123", b"z"])
def test_a_wrong_message_is_answered_and_goes_no_further(server, bad):
    p = Page(server())
    p.receive()
    p.send(bad)
    assert p.receive()["event"] == "error"
    p.send('{"type": "interrupt"}')
    assert p.receive()["kind"] == "i"
    p.close()


def test_one_talks_at_a_time(server):
    port = server()
    one = Page(port)
    one.receive()
    assert Page(port).status == 409
    one.close()
    for _ in range(50):                                 # the place is free again
        two = Page(port)
        if two.status == 101:
            return two.close()
        time.sleep(0.05)
    raise AssertionError("still busy")


def test_the_engine_ends(server):
    p = Page(server())
    p.receive()
    p.send('{"type": "note", "text": "die"}')
    assert p.receive() == {"event": "error", "text": "the engine ended"}
    assert p.receive() == (8, b"\x03\xe8")
    p.close()


def test_other_sites_and_names_stay_out(server):
    port = server()
    assert Page(port, Origin="http://evil.example").status == 403
    assert Page(port, Host="evil.example").status == 403
    assert Page(port, Origin=f"http://127.0.0.1:{port}").status == 101
    port = server(key="s3cret")
    assert Page(port).status == 401
    assert Page(port, "/v1/live?key=wrong").status == 401
    assert Page(port, "/v1/live?key=s3cret").status == 101


def test_without_live(server):
    assert Page(server(live=False)).status == 501


def test_the_page(server):
    import urllib.request
    base = f"http://127.0.0.1:{server()}"
    html = urllib.request.urlopen(base + "/live").read().decode()
    for path in re.findall(r'(?:src|href)="(/[^"]+)"', html) + ["/live/sound.js"]:
        assert urllib.request.urlopen(base + path).read()
    js = (ROOT / "serve" / "omni" / "page.js").read_text()
    assert set(re.findall(r'\$\("(\w+)"\)', js)) <= set(re.findall(r'id="(\w+)"', html))


def test_the_small_models_card():
    from serve.engine.vision import child_env, live_card
    cfg = {"args": ["--live-gpu", "0", "--gpu", "0"], "gpu": "1", "gpu_smi": [1]}
    live_card(cfg)
    assert cfg["args"] == ["--live-gpu", "1", "--gpu", "0"] and child_env(cfg)["CUDA_VISIBLE_DEVICES"] == "1,0"
    cfg = {"args": ["--gpu", "0,1", "--live-gpu", "0"], "gpu": "1,0", "gpu_smi": [1, 0]}
    live_card(cfg)
    assert cfg["args"][-1] == "1" and child_env(cfg)["CUDA_VISIBLE_DEVICES"] == "1,0"
