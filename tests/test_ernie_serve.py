"""ERNIE-5.5-Flash in the server: serve/ernie.py's prompt (Baidu's renderer) and its output parser.

The round trip is the main check: an assistant turn rendered by Baidu's renderer, fed back to ErnieOutputParser as
the model would write it (after the prompt's <ernie:think>), gives back the same reasoning, answer and calls.
ERNIE_REF_DIR=<the model's HF folder> also checks the vendored renderer against Baidu's encoding_ernie.py byte for byte.
"""
from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve.ernie import (CALL, CALL_END, END, MASK, START, THINK, THINK_END, ErnieOutputParser,  # noqa: E402
                         ErnieTranslator, effort_of, render, to_ernie_force)

TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "the weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                   "required": ["city"]}}}]
FLAT = [t["function"] for t in TOOLS]


def parse(text, thinking=True, tools=None, step=None, reason="stop"):
    p = ErnieOutputParser(thinking=thinking, tools=tools or [], stream_tools=True, recover=True)
    evs = []
    if step:
        for i in range(0, len(text), step):
            evs += p.feed(text[i:i + step])
    else:
        evs += p.feed(text)
    evs += p.finish(reason)
    reasoning = "".join(e.text for e in evs if e.kind == "reasoning")
    content = "".join(e.text for e in evs if e.kind == "content")
    calls = [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]
    return reasoning, content, calls


def assistant_written(message, tools=None):
    """What the model writes for `message`: its rendered assistant body after the prompt's own <ernie:think>."""
    full = render([{"role": "user", "content": "q"}, message, {"role": "user", "content": "next"}], tools)
    head = "<|ernie:im_start|>assistant\n"
    body = full[full.index(head) + len(head):]
    body = body[:body.index(END) + len(END)]
    assert body.startswith(THINK)
    return body[len(THINK):]


class RenderTest(unittest.TestCase):
    def test_generation_prompt(self):
        p = render([{"role": "user", "content": "hi"}])
        self.assertTrue(p.startswith("<|ERNIE_MASK|><|ernie:im_start|>system\n<ernie:global_setting>\nreasoning_effort=high"))
        self.assertTrue(p.endswith("<|ernie:im_start|>user\nhi<|ernie:im_end|>\n<|ernie:im_start|>assistant\n<ernie:think>"))

    def test_thinking_off_and_effort(self):
        off = render([{"role": "user", "content": "hi"}], kwargs={"enable_thinking": False})
        self.assertTrue(off.endswith("assistant\n<ernie:think></ernie:think>"))
        self.assertNotIn("reasoning_effort", off)
        low = render([{"role": "user", "content": "hi"}], kwargs={"reasoning_effort": "low"})
        self.assertIn("reasoning_effort=low", low)
        self.assertIn("reasoning_effort=high", render([{"role": "user", "content": "x"}], kwargs={"reasoning_effort": "max"}))
        self.assertEqual(effort_of({"reasoning_effort": "none"})[0], False)

    def test_tools_and_system(self):
        p = render([{"role": "system", "content": "be brief"}, {"role": "user", "content": "w?"}], TOOLS)
        self.assertIn("<ernie:system_setting>\nbe brief\n</ernie:system_setting>", p)
        self.assertIn("parallel_tool_calls=True", p)
        self.assertIn('<ernie:tool_list>\n[{"function": {"description": "the weather", "name": "get_weather"', p)

    @unittest.skipUnless(os.environ.get("ERNIE_REF_DIR"), "ERNIE_REF_DIR not set")
    def test_vendored_renderer_is_baidus(self):
        ref = Path(os.environ["ERNIE_REF_DIR"]) / "encoding_ernie.py"
        ours = (ROOT / "serve" / "ernie_encoding.py").read_text(encoding="utf-8")
        self.assertTrue(ours.endswith(ref.read_text(encoding="utf-8")))


class ParseTest(unittest.TestCase):
    def test_round_trip_reasoning_answer_calls(self):
        msg = {"role": "assistant", "reasoning_content": "Check the weather.", "content": "Looking it up.",
               "tool_calls": [{"id": "a", "type": "function",
                               "function": {"name": "get_weather", "arguments": {"city": "Melbourne", "days": 3}}}]}
        text = assistant_written(msg, TOOLS)
        for step in (None, 1, 3, 7):
            r, c, calls = parse(text, tools=FLAT, step=step)
            self.assertEqual(r.strip(), "Check the weather.")
            self.assertEqual(c.strip(), "Looking it up.")
            self.assertEqual(calls, [("get_weather", {"city": "Melbourne", "days": 3})], step)

    def test_two_calls_and_special_characters(self):
        args = {"city": 'Ho"bart <&> 中文', "days": 2}
        msg = {"role": "assistant", "content": "",
               "tool_calls": [{"id": "a", "type": "function", "function": {"name": "get_weather", "arguments": args}},
                              {"id": "b", "type": "function",
                               "function": {"name": "get_weather", "arguments": {"city": "Perth"}}}]}
        r, c, calls = parse(assistant_written(msg, TOOLS), tools=FLAT, step=2)
        self.assertEqual(calls, [("get_weather", args), ("get_weather", {"city": "Perth"})])
        self.assertEqual(c.strip(), "")

    def test_thinking_off_reply_is_the_answer(self):
        r, c, calls = parse("Just the answer." + END, thinking=False)
        self.assertEqual((r, c.strip(), calls), ("", "Just the answer.", []))

    def test_a_lone_angle_bracket_is_text(self):
        r, c, _ = parse("a < b" + THINK_END + "x <e y" + END, step=1)
        self.assertEqual(r.strip(), "a < b")
        self.assertEqual(c.strip(), "x <e y")

    def test_cut_call_block_keeps_closed_invokes(self):
        text = "t" + THINK_END + CALL + '\n<invoke name="get_weather"><parameter name="city">Ade</parameter></invoke>\n<inv'
        _, _, calls = parse(text, tools=FLAT, reason="length")
        self.assertEqual(calls, [("get_weather", {"city": "Ade"})])

    def test_translator_clean_points(self):
        t = ErnieTranslator(thinking=True)
        t.feed("abc")
        self.assertTrue(t.clean)
        t.feed("</ernie:th")
        self.assertFalse(t.clean)

    def test_force_spelling(self):
        self.assertEqual(to_ernie_force("<tool_call>\n<function=get_weather>\n"),
                         CALL + '\n<invoke name="get_weather">')

    def test_quoted_ernie_markers_stay_verbatim_in_one_shot_and_streaming(self):
        code = f"a {THINK} b {THINK_END} c {CALL} d {START} e {END} f {MASK} g"
        raw = (THINK_END + CALL + f'\n<invoke name="write_file"><parameter name="content">{code}</parameter>'
               + '</invoke>\n' + CALL_END + END)
        tools = [{"name": "write_file", "parameters": {"type": "object", "properties": {
            "content": {"type": "string"}}}}]
        for step in (None, 1, 2, 5, 11):
            with self.subTest(step=step):
                r, c, calls = parse(raw, tools=tools, step=step)
                self.assertEqual((r, c.strip(), calls), ("", "", [("write_file", {"content": code})]))

    def test_invoke_tags_inside_parameter_values_do_not_truncate_call(self):
        snippet = 'end = text.find("</invoke>", m.end())\nexample = \'<invoke name="nested">x</invoke>\''
        raw = (THINK_END + CALL
               + f'\n<invoke name="write_file"><parameter name="content">{snippet}</parameter>'
               + '<parameter name="path">serve/ernie.py</parameter></invoke>\n' + CALL_END)
        tools = [{"name": "write_file", "parameters": {"type": "object", "properties": {
            "content": {"type": "string"}, "path": {"type": "string"}}}}]
        for step in (None, 1, 3, 7):
            with self.subTest(step=step):
                _, c, calls = parse(raw, tools=tools, step=step)
                self.assertEqual(c.strip(), "")
                self.assertEqual(calls, [("write_file", {"content": snippet, "path": "serve/ernie.py"})])

        # A truncated invoke whose parameter value contained </invoke> is still unclosed and dropped
        truncated = (THINK_END + CALL
                     + '\n<invoke name="write_file"><parameter name="content">see </invoke></parameter>')
        self.assertEqual(parse(truncated, tools=tools, reason="length")[2], [])

        # An invoke with an unclosed parameter before </invoke> is malformed and dropped rather than emitted partial
        unclosed_param = (THINK_END + CALL
                          + '\n<invoke name="write_file"><parameter name="path">a.py</parameter>'
                          + '<parameter name="content">cut</invoke>\n' + CALL_END)
        self.assertEqual(parse(unclosed_param, tools=tools)[2], [])

        # An unclosed earlier invoke is discarded while a complete following invoke still parses
        recovered = (THINK_END + CALL
                     + '\n<invoke name="broken"><parameter name="a">1</parameter>\n'
                     + '<invoke name="get_weather"><parameter name="city">Perth</parameter></invoke>\n' + CALL_END)
        self.assertEqual(parse(recovered, tools=FLAT)[2], [("get_weather", {"city": "Perth"})])

    def test_direct_call_emission_keeps_special_keys_qwen_tags_aliases_and_stream_events(self):
        qwen_text = "x = '</function>\\n</tool_call>'\n<parameter=raw>\n"
        raw = (THINK_END + CALL
               + f'\n<invoke name="mcp_fs__write"><parameter name="a>b">val</parameter>'
               + f'<parameter name="content">{qwen_text}</parameter>'
               + '<parameter name="flag">true</parameter>'
               + '<parameter name="empty"></parameter>'
               + '<parameter name="newlines">\nline1\n</parameter>'
               + '<parameter name="count">3</parameter></invoke>\n' + CALL_END)
        tools = [{"name": "mcp_fs.write", "parameters": {"type": "object", "properties": {
            "a>b": {"type": "string"}, "content": {"type": "string"}, "flag": {"type": "string"},
            "empty": {"type": "string"}, "newlines": {"type": "string"}, "count": {"type": "integer"}}}}]
        want = {"a>b": "val", "content": qwen_text, "flag": "true", "empty": "", "newlines": "\nline1\n", "count": 3}
        for step in (None, 1, 4):
            with self.subTest(step=step):
                _, c, calls = parse(raw, tools=tools, step=step)
                self.assertEqual((c.strip(), calls), ("", [("mcp_fs.write", want)]))

        for stream_tools in (True, False):
            p = ErnieOutputParser(thinking=True, tools=tools, stream_tools=stream_tools, recover=True)
            evs = p.feed(raw) + p.finish("stop")
            kinds = [e.kind for e in evs if e.kind in ("tool_start", "tool_args", "tool_call")]
            if stream_tools:
                self.assertEqual(kinds, ["tool_start", "tool_args", "tool_call"])
                start_ev, args_ev, call_ev = [e for e in evs if e.kind in ("tool_start", "tool_args", "tool_call")]
                self.assertEqual(start_ev.call.id, call_ev.call.id)
                self.assertEqual(args_ev.call.id, call_ev.call.id)
                self.assertEqual(json.loads(args_ev.text), want)
            else:
                self.assertEqual(kinds, ["tool_call"])

    def test_text_ending_in_angle_bracket_before_call_is_flushed_in_order(self):
        raw = (THINK_END + "a <" + CALL
               + '\n<invoke name="get_weather"><parameter name="city">Hobart</parameter></invoke>\n' + CALL_END)
        p = ErnieOutputParser(thinking=True, tools=FLAT, stream_tools=True, recover=True)
        evs = p.feed(raw) + p.finish("stop")
        kinds = [e.kind for e in evs if e.kind in ("content", "tool_start", "tool_call")]
        self.assertEqual(kinds[0], "content")
        self.assertLess(kinds.index("content"), kinds.index("tool_start"))
        self.assertEqual("".join(e.text for e in evs if e.kind == "content"), "a <")
        self.assertEqual([(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"],
                         [("get_weather", {"city": "Hobart"})])


if __name__ == "__main__":
    unittest.main()
