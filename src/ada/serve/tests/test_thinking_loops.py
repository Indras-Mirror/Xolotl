"""A thinking that repeats itself is closed and answered: one token, or a longer passage word for word. A passage
repeated a few times, a list of similar lines and code quoted twice are not loops."""
from __future__ import annotations

import contextlib
import io
import random
import threading
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.service import Service
from serve.service_think import ThinkWatch
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]


def fires(tokens, limit=256):
    """How many tokens the watch reads before it calls a loop, and why (None: never)."""
    w = ThinkWatch()
    for i, t in enumerate(tokens, 1):
        w.token(t, True)
        why = w.looped(limit)
        if why:
            return i, why
    return None


class Watch(unittest.TestCase):
    def setUp(self):
        r = random.Random(7)
        self.text = [r.randrange(50000) for _ in range(4000)]

    def test_one_token(self):
        self.assertEqual(fires(self.text[:100] + [9] * 300), (356, "repeated one token 256 times"))

    def test_a_phrase(self):
        phrase = self.text[200:212]                                   # 12 tokens, as in issue #250
        at, why = fires(self.text[:100] + phrase * 100)
        self.assertLess(at, 100 + 12 + 256 + 12)
        self.assertIn("repeated the same 12 tokens", why)

    def test_a_long_passage_needs_two_whole_copies_more(self):
        passage = self.text[1000:2000]
        self.assertIsNone(fires(self.text[:100] + passage * 2 + self.text[2000:3000]))
        at, why = fires(self.text[:100] + passage * 4)
        self.assertGreaterEqual(at, 100 + 3 * 1000)
        self.assertLess(at, 100 + 3 * 1000 + 20)
        self.assertIn("1000 tokens", why)

    def test_a_phrase_with_a_repeated_part_inside(self):
        self.assertIsNotNone(fires(([1, 2, 3, 4, 5, 6, 7] * 2 + [8, 9]) * 40))

    def test_no_loop(self):
        self.assertIsNone(fires(self.text))
        lines = [x for n in range(200) for x in (11, 12, 13, 14, 15, 16, 17, 1000 + n, 18)]    # a table: one new token a line
        self.assertIsNone(fires(lines))
        self.assertIsNone(fires(self.text[:12] * 15 + self.text[12:900]))                      # 15 times, then it goes on

    def test_off_and_reset(self):
        self.assertIsNone(fires([9] * 2000, limit=0))
        w = ThinkWatch()
        for _ in range(3):
            for t in self.text[:12] * 10:
                w.token(t, True)
            w.token(1, False)                                          # the thinking ended: the count starts again
        self.assertEqual(w.looped(256), "")


class Served(unittest.TestCase):
    def reply(self, script, limit=None):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, script, max_context=32768), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        if limit is not None:
            svc.thinking_loop_tokens = limit
        with contextlib.redirect_stdout(io.StringIO()) as out:
            got = list(svc.run(tok.encode("hi"), True, None, 9000, {}, threading.Event()))
        done = [x for kind, x in got if kind == "done"][0]
        text = {k: "".join(x.text for kind, x in got if kind == "event" and x.kind == k) for k in ("reasoning", "content")}
        return done, text, out.getvalue()

    def test_the_thinking_is_closed_and_answered(self):
        loop = "Wait, let me check the file again. " * 200
        done, text, log = self.reply(["First, " + loop, "It is 4."])
        self.assertIn("repeated the same 35 tokens", log)
        self.assertLess(len(text["reasoning"]), 500)
        self.assertEqual(text["content"].strip(), "It is 4.")
        self.assertEqual(done["finish"], "stop")

    def test_zero_turns_it_off(self):
        loop = "Wait, let me check the file again. " * 60
        _, text, log = self.reply([loop + "</think>\n\nIt is 4."], limit=0)
        self.assertNotIn("repeated", log)
        self.assertEqual(text["reasoning"].strip(), loop.strip())


if __name__ == "__main__":
    unittest.main()
