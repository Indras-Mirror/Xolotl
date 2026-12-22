"""Mistral 5 pictures through the server: the template's one [IMG] takes one [IMG] per row of the engine's block (its
[IMG_BREAK] and [IMG_END] rows included), through the OpenAI endpoint and over HTTP; pictures keep their order, a picture in
a later turn is read in place, and text that spells the marker stays text. The encoder is a stand-in that reports the rows
(no engine, no pack)."""
import base64
import json
import tempfile
import unittest
import urllib.request
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.handler import serve
from serve.models.mistral5 import EOS, IMAGE, Mistral5
from serve.service import Service
from serve.tests.test_mistral5_calls import Tok

PNG = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\0" * 24).decode()   # the stand-in encoder never decodes it
URL = "data:image/png;base64," + PNG


class Encoder:
    """The engine's encoder as the service sees it: each picture's rows, in the order it was given them."""
    in_engine = True
    mode = "dynamic"

    def __init__(self, d: Path, rows: list[int]):
        self.dir, self.rows, self.seen = d, rows, []
        self.file = d / "rows.sve"
        self.file.write_bytes(b"rows")

    def read(self, sources, allowed=None):
        return sources

    def encode(self, sources):
        self.seen.append(list(sources))
        return self.file, self.rows[:len(sources)]


class Pictures(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tok = Tok()
        self.tok = tok
        self.engine = MockEngine(tok, "x", max_context=8192)
        self.engine.scripts = [tok.encode("[THINK]ok[/THINK]A red circle." + EOS, parse_special=True)]
        self.engine.script = self.engine.scripts[0]
        self.encoder = Encoder(Path(tmp.name), [6, 9])
        dialect = Mistral5()
        self.svc = Service(self.engine, tok, dialect.template(""), model_name="m5", dialect=dialect, vision=self.encoder)
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def chat(self, messages):
        req = urllib.request.Request(self.base + "/v1/chat/completions", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"model": "m5", "max_tokens": 60, "messages": messages}).encode())
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read().decode())

    def pads(self):
        return self.engine.last_prompt.count(self.tok.encode(IMAGE, parse_special=True)[0])

    def picture(self, *parts):
        return {"role": "user", "content": [*parts]}

    def test_a_picture_takes_one_marker_per_row(self):
        r = self.chat([self.picture({"type": "image_url", "image_url": {"url": URL}}, {"type": "text", "text": "What is this?"})])
        self.assertEqual(r["choices"][0]["message"]["content"], "A red circle.")
        self.assertEqual(self.pads(), 6)
        self.assertEqual(self.encoder.seen, [[URL]])
        self.assertEqual(r["usage"]["prompt_tokens"], len(self.engine.last_prompt))

    def test_two_pictures_keep_their_order(self):
        self.chat([self.picture({"type": "image_url", "image_url": {"url": URL}}, {"type": "text", "text": "and"},
                                {"type": "image_url", "image_url": {"url": URL + "AA"}})])
        self.assertEqual(self.pads(), 15)
        self.assertEqual(self.encoder.seen, [[URL, URL + "AA"]])

    def test_adjacent_pictures_in_one_message_expand_contiguously(self):
        self.chat([self.picture({"type": "text", "text": "Attached:"},
                                {"type": "image_url", "image_url": {"url": URL}},
                                {"type": "image_url", "image_url": {"url": URL + "AA"}})])
        pad = self.tok.encode(IMAGE, parse_special=True)[0]
        self.assertEqual(self.pads(), 15)
        self.assertEqual(self.encoder.seen, [[URL, URL + "AA"]])
        first = self.engine.last_prompt.index(pad)
        self.assertEqual(self.engine.last_prompt[first:first + 15], [pad] * 15)

    def test_consecutive_image_only_user_messages(self):
        self.chat([self.picture({"type": "image_url", "image_url": {"url": URL}}),
                   self.picture({"type": "image_url", "image_url": {"url": URL + "AA"}})])
        self.assertEqual(self.pads(), 15)
        self.assertEqual(self.encoder.seen, [[URL, URL + "AA"]])

    def test_a_picture_in_a_later_turn(self):
        self.chat([{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"},
                   self.picture({"type": "image_url", "image_url": {"url": URL}}, {"type": "text", "text": "this?"})])
        self.assertEqual(self.pads(), 6)
        text = self.tok.decode(self.engine.last_prompt)
        self.assertLess(text.index("hello"), text.index(IMAGE))

    def test_a_picture_in_a_tool_result(self):
        call = {"id": "c1", "type": "function", "function": {"name": "shot", "arguments": "{}"}}
        tools = [{"type": "function", "function": {"name": "shot", "description": "d", "parameters": {"type": "object", "properties": {}}}}]
        for effort in (None, "low", "max"):
            body = {"model": "m5", "max_tokens": 60, "tools": tools, "messages": [
                {"role": "user", "content": "look"}, {"role": "assistant", "content": "", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "c1", "content": [{"type": "image_url", "image_url": {"url": URL}}]}]}
            if effort:
                body["reasoning_effort"] = effort
            req = urllib.request.Request(self.base + "/v1/chat/completions", headers={"Content-Type": "application/json"},
                                         data=json.dumps(body).encode())
            with urllib.request.urlopen(req, timeout=10) as r:
                self.assertEqual(r.status, 200)
            self.assertEqual(self.pads(), 6)
            self.assertLess(self.tok.decode(self.engine.last_prompt).index("[TOOL_RESULTS]"),
                            self.tok.decode(self.engine.last_prompt).index(IMAGE))

    def test_text_that_spells_the_marker_stays_text(self):
        self.chat([self.picture({"type": "text", "text": "the template writes " + IMAGE + " per picture"},
                                {"type": "image_url", "image_url": {"url": URL}})])
        self.assertEqual(self.pads(), 6)
        self.assertIn("the template writes ", self.tok.decode(self.engine.last_prompt))


if __name__ == "__main__":
    unittest.main()
