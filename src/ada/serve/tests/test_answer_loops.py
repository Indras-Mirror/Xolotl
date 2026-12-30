"""An answer that repeats itself word for word ends the reply when answer-loop-tokens is set, in a call's arguments too. The
thinking does not count, repeats below the limit stay, and without the setting nothing changes."""
from __future__ import annotations

import contextlib
import io
import json
import threading
import unittest
import urllib.request
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.models import deepseek41_encoding as enc
from serve.models.deepseek41 import DeepSeek41
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
LINE = "I will check the whole file again.\n"              # 35 characters, one token each here
ROW = "<tr><td>0</td><td>0</td></tr>\n"


class Answer(unittest.TestCase):
    def reply(self, script, limit=256, cap=30000):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, script, max_context=32768), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        if limit is not None:
            svc.answer_loop_tokens = limit
        with contextlib.redirect_stdout(io.StringIO()) as out:
            got = list(svc.run(tok.encode("hi"), True, None, cap, {}, threading.Event()))
        done = [x for kind, x in got if kind == "done"][0]
        text = {k: "".join(x.text for kind, x in got if kind == "event" and x.kind == k) for k in ("reasoning", "content")}
        return done["finish"], text["reasoning"].strip(), text["content"].strip(), out.getvalue()

    def test_the_reply_ends_as_cut(self):
        finish, thought, said, log = self.reply(["Short.</think>\n\nDone:\n" + LINE * 40 + "The end."])
        self.assertEqual((finish, thought), ("length", "Short."))
        self.assertTrue(("Done:\n" + LINE * 40).startswith(said))
        self.assertLess(len(said), len("Done:\n") + 256 + 2 * len(LINE))
        self.assertIn("the answer repeated the same 35 tokens for 256 tokens, ending the reply", log)

    def test_off_by_default(self):
        finish, _, said, log = self.reply(["Short.</think>\n\n" + LINE * 40 + "The end."], limit=None)
        self.assertEqual((finish, said), ("stop", LINE * 40 + "The end."))
        self.assertNotIn("ending the reply", log)

    def test_repeats_below_the_limit_stay(self):
        page = "<table>\n" + ROW * 30 + "</table>"
        finish, _, said, _ = self.reply(["Short.</think>\n\n" + page], limit=1024)
        self.assertEqual((finish, said), ("stop", page))

    def test_the_thinking_does_not_count(self):
        finish, thought, said, _ = self.reply([LINE * 6 + "</think>\n\n" + LINE * 6 + "The end."])   # 210 and 210, not 420
        self.assertEqual((finish, thought, said), ("stop", (LINE * 6).strip(), LINE * 6 + "The end."))


class DsTok(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + [enc.bos_token, enc.eos_token, enc.USER_SP_TOKEN, enc.ASSISTANT_SP_TOKEN, enc.SYSTEM_SP_TOKEN]


class CallArguments(unittest.TestCase):
    def test_a_call_whose_argument_loops_is_not_sent_as_whole(self):
        tok, dialect = DsTok(), DeepSeek41()
        call = ('<｜DSML｜ calls>\n<｜DSML｜ invoke name="write_file">\n<｜DSML｜ parameter name="content" string="true">' + LINE * 40 +
                "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>")
        svc = Service(MockEngine(tok, call + enc.eos_token, max_context=32768), tok, dialect.template(""), dialect=dialect, model_name="ds")
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        body = {"model": "ds", "max_tokens": 30000, "reasoning_effort": "none", "messages": [{"role": "user", "content": "q"}],
                "tools": [{"type": "function", "function": {"name": "write_file", "parameters": {"type": "object"}}}]}
        sizes = {}
        for limit in (0, 256):
            svc.answer_loop_tokens = limit
            req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions",
                                         data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            with contextlib.redirect_stdout(io.StringIO()), urllib.request.urlopen(req, timeout=30) as r:
                got = json.loads(r.read())
            choice = got["choices"][0]
            calls = [json.loads(c["function"]["arguments"]) for c in choice["message"].get("tool_calls") or []]
            sizes[limit] = (choice["finish_reason"], calls, got["usage"]["completion_tokens"])
        self.assertEqual(sizes[0][:2], ("tool_calls", [{"content": LINE * 40}]))
        self.assertEqual(sizes[256][:2], ("length", []))
        self.assertLess(sizes[256][2], 600)


if __name__ == "__main__":
    unittest.main()
