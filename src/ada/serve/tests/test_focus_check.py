"""XOLOTL_FOCUS_CHECK: a model that wants to stop thinking under Focus decides once more without it, from the same place."""
from __future__ import annotations

import os
import threading
import unittest
from pathlib import Path
from unittest import mock

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
ON = {"XOLOTL_FOCUS_CHECK": "1", "XOLOTL_STEER": "focus.str"}


class Tok(ByteTokenizer):
    SPECIALS = [*ByteTokenizer.SPECIALS, "<think>", "</think>"]    # one token each, as DeepSeek's
    ALWAYS = ("<think>", "</think>")


class FocusCheck(unittest.TestCase):
    def reply(self, scripts, env, sampling=None, tok=None):
        tok = tok or Tok()
        self.engine = MockEngine(tok, scripts)
        svc = Service(self.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.prompt = tok.encode("<|im_start|>assistant\n<think>\n", parse_special=True)
        with mock.patch.dict(os.environ, env):
            out = list(svc.run(list(self.prompt), True, None, 4000, sampling, threading.Event()))
        evs = [e for k, e in out if k == "event"]
        self.tok = tok
        return ("".join(e.text or "" for e in evs if e.kind == "reasoning"), "".join(e.text or "" for e in evs if e.kind == "content"))

    def test_it_goes_on_where_the_job_is_open(self):
        think, answer = self.reply(["Total 106.</think>\n\nshort", " Add a line: 156.</think>\n\nlong"], ON, {"seed": 3})
        self.assertEqual((think.strip(), answer.strip()), ("Total 106. Add a line: 156.", "long"))
        self.assertEqual(len(self.engine.requests), 2)
        self.assertEqual(self.engine.requests[1][0], list(self.prompt) + self.tok.encode("Total 106.", parse_special=True))
        self.assertEqual(self.engine.requests[1][1]["focus"], 0)
        self.assertEqual(self.engine.requests[1][1]["seed"], 3)

    def test_it_stops_when_both_agree(self):
        think, answer = self.reply(["Total 156.</think>\n\nx", "</think>\n\nlong"], ON)
        self.assertEqual((think.strip(), answer.strip()), ("Total 156.", "long"))
        self.assertEqual(len(self.engine.requests), 2)

    def test_off(self):
        script = ["Total 106.</think>\n\nshort", "never read"]
        for env, sampling in (({**ON, "XOLOTL_FOCUS_CHECK": "0"}, None), ({**ON, "XOLOTL_STEER": ""}, None), (ON, {"focus": 0}), (ON, {"focus": False})):
            think, answer = self.reply(script, env, sampling)
            self.assertEqual((think.strip(), answer.strip()), ("Total 106.", "short"))
            self.assertEqual(len(self.engine.requests), 1)

    def test_a_spelled_tag_is_left_alone(self):
        think, answer = self.reply(["Total 106.</think>\n\nshort", "never read"], ON, None, ByteTokenizer())
        self.assertEqual((think.strip(), answer.strip(), len(self.engine.requests)), ("Total 106.", "short", 1))


class FocusByJob(unittest.TestCase):
    def test_only_a_request_with_tools_keeps_the_push(self):
        by, tool = Service.focus_by_job, [{"name": "read_file"}]
        on = {"XOLOTL_FOCUS_TOOLS": "1", "XOLOTL_STEER": "focus.str"}
        with mock.patch.dict(os.environ, on):
            self.assertEqual(by({"seed": 3}, None), {"seed": 3, "focus": 0})
            self.assertEqual(by(None, []), {"focus": 0})
            self.assertEqual(by({"seed": 3}, tool), {"seed": 3})
            for asked in (True, 1, 0.5, False):    # the request's own word holds
                self.assertEqual(by({"focus": asked}, None), {"focus": asked})
        for off in ({**on, "XOLOTL_FOCUS_TOOLS": "0"}, {**on, "XOLOTL_STEER": ""}):
            with mock.patch.dict(os.environ, off):
                self.assertEqual(by({"seed": 3}, None), {"seed": 3})

    def test_the_engine_gets_it(self):
        seen = FocusCheck.reply(self, ["One.</think>\n\ntwo"], {"XOLOTL_FOCUS_TOOLS": "1", "XOLOTL_STEER": "focus.str", "XOLOTL_FOCUS_CHECK": "1"})
        self.assertEqual((seen[1].strip(), len(self.engine.requests)), ("two", 1))   # no push, so no second opinion either

if __name__ == "__main__":
    unittest.main()
