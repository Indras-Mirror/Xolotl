"""Terminal chat keeps only completed turns in the next request. No model or server required."""
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import chat  # noqa: E402


def chunk(text):
    return b"data: " + json.dumps({"choices": [{"delta": {"content": text}}]}).encode() + b"\n\n"


DONE = b"data: [DONE]\n\n"


class TestChatStream(unittest.TestCase):
    def run_chat(self, middle):
        replies = [chunk("first answer") + DONE, middle, chunk("last answer") + DONE]
        output = io.StringIO()
        prompts = io.StringIO("one\ntwo\nthree\n/quit\n")
        with patch.object(sys, "argv", ["chat.py"]), patch.object(sys, "stdin", prompts), redirect_stdout(output):
            with patch("urllib.request.urlopen", side_effect=map(io.BytesIO, replies)) as send:
                self.assertEqual(chat.main(), 0)
        self.assertEqual(send.call_count, 3)
        return json.loads(send.call_args.args[0].data)["messages"], output.getvalue()

    def test_failed_turn_is_not_replayed(self):
        error = b'data: {"error":{"type":"server_error","message":"engine stopped"}}\n\n'
        for end, message in [(error + DONE, "engine stopped"), (b"", "[DONE]"), (b"data: {\n\n", "invalid")]:
            with self.subTest(end=end):
                history, output = self.run_chat(chunk("partial") + end)
                self.assertEqual(history, [
                    {"role": "user", "content": "one"},
                    {"role": "assistant", "content": "first answer"},
                    {"role": "user", "content": "three"},
                ])
                self.assertIn(message, output)
                self.assertIn("last answer", output)
                self.assertNotIn("partiallast answer", output)

    def test_done_ends_the_turn(self):
        for marker in (DONE, b"data:[DONE]\n\n"):
            with self.subTest(marker=marker):
                history, _ = self.run_chat(b": keep-alive\n\n" + chunk("second answer") + marker + chunk("late"))
                self.assertEqual(history[-2], {"role": "assistant", "content": "second answer"})


if __name__ == "__main__":
    unittest.main()
