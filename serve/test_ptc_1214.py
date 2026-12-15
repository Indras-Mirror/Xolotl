"""Parallel (multiple) tool calls for DeepSeek-V4.1-1214 through the serve path (CPU only).

Covers the DSML parser with several invokes in one assistant turn (interleaved text/thinking, stream
chunk boundaries inside tags) and byte-equal prompt encoding of multi tool_calls + multi tool results
against the 1214 reference encoding (encoding/encoding.py in the model repo; skipped when absent).
"""
from __future__ import annotations

import copy
import importlib.util
import sys
import unittest
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "v41"))
sys.path.insert(0, str(ROOT / "tools" / "v41" / "serve"))

from serve.dsml import DsmlOutputParser, DsmlTranslator  # noqa: E402
from serve.frontend import openai_to_messages, anthropic_to_messages  # noqa: E402
import dsv41_encoding as E  # noqa: E402

REFERENCE = Path("/media/Crucial1TB/models/DeepSeek-V4.1-Flash-1214/encoding/encoding.py")

TOOLS = [{"name": "get_weather", "description": "weather",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}},
         {"name": "lookup", "description": "look up",
          "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}},
         {"name": "ping", "description": "ping", "parameters": {"type": "object", "properties": {}}}]


def call(*invokes) -> str:
    """The 1214 DSML bytes: leading space after the token, several invokes in one calls block."""
    out = ["\n\n<｜DSML｜ calls>"]
    for name, params in invokes:
        out.append(f'<｜DSML｜ invoke name="{name}">')
        for p, v, is_str in params:
            out.append(f'<｜DSML｜ parameter name="{p}" string="{"true" if is_str else "false"}">{v}</｜DSML｜ parameter>')
        out.append("</｜DSML｜ invoke>")
    out.append("</｜DSML｜ calls>")
    return "\n".join(out)


FOUR_CALLS = call(("get_weather", [("city", "A", True), ("days", "1", False)]),
                  ("lookup", [("query", "two words", True)]),
                  ("ping", []),
                  ("get_weather", [("city", "B", True)]))


class ParserMultiCall(unittest.TestCase):
    def run_parser(self, text, step=1):
        p = DsmlOutputParser(thinking=True, tools=TOOLS, stream_tools=True)
        evs = []
        for i in range(0, len(text), step):
            evs += p.feed(text[i:i + step])
        evs += p.finish("stop")
        return evs

    def test_four_invokes_in_one_message_interleaved_with_thinking(self):
        want = [("get_weather", {"city": "A", "days": 1}), ("lookup", {"query": "two words"}),
                ("ping", {}), ("get_weather", {"city": "B"})]
        text = "4 < 7 so check.</think>Calling several." + FOUR_CALLS
        for step in (1, 2, 3, 5, 7, 64, 10000):
            with self.subTest(step=step):
                evs = self.run_parser(text, step)
                calls = [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]
                self.assertEqual(calls, want)
                reasoning = "".join(e.text for e in evs if e.kind == "reasoning")
                self.assertEqual(reasoning, "4 < 7 so check.")
                content = "".join(e.text for e in evs if e.kind == "content")
                self.assertEqual(content.strip(), "Calling several.")
                ids = [e.call.id for e in evs if e.kind == "tool_call"]
                starts = [e.call.id for e in evs if e.kind == "tool_start"]
                self.assertEqual(len(set(ids)), 4)
                self.assertEqual(sorted(starts), sorted(ids))
                streamed = "".join(e.text for e in evs if e.kind == "tool_args")
                self.assertEqual(streamed, '{"city":"A","days":1}{"query":"two words"}{}{"city":"B"}')

    def test_two_calls_blocks_with_text_between(self):
        text = ("First.</think>" + call(("get_weather", [("city", "A", True)])) +
                "Between blocks.\n" + call(("lookup", [("query", "q", True)])) + "after</think>")
        evs = self.run_parser(text, step=3)
        calls = [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]
        self.assertEqual(calls, [("get_weather", {"city": "A"}), ("lookup", {"query": "q"})])

    def test_bare_dsml_token_without_spaces_still_reads(self):
        # V4-style spelling (the parser tolerates it) maps to the same calls.
        text = ('<｜DSML｜tool_calls><｜DSML｜invoke name="lookup">'
                '<｜DSML｜parameter name="query" string="true">x</｜DSML｜parameter>'
                '</｜DSML｜invoke><｜DSML｜invoke name="ping"></｜DSML｜invoke></｜DSML｜tool_calls>')
        evs = self.run_parser("</think>" + text, step=2)
        calls = [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]
        self.assertEqual(calls, [("lookup", {"query": "x"}), ("ping", {})])

    def test_translator_stream_split_inside_tag_matches_one_shot(self):
        text = "hi" + FOUR_CALLS + "bye"
        t = DsmlTranslator()
        one = t.feed(text) + t.flush()
        for step in (1, 2, 4, 9):
            t = DsmlTranslator()
            got = "".join(t.feed(text[i:i + step]) for i in range(0, len(text), step)) + t.flush()
            self.assertEqual(got, one, step)
        self.assertTrue(one.startswith("hi\n\n<tool_call>\n<function=get_weather>\n"))


class EncoderMultiCall(unittest.TestCase):
    def test_dsv41_encoder_matches_reference_on_multi_call_conversations(self):
        if not REFERENCE.exists():
            self.skipTest(f"1214 reference encoding not present at {REFERENCE}")
        spec = importlib.util.spec_from_file_location("ref_1214_encoding", REFERENCE)
        ref = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ref)
        tool_defs = [{"type": "function", "function": t} for t in TOOLS]
        convs = {
            "two_calls_ordered_results": [
                {"role": "system", "content": "sys", "tools": tool_defs},
                {"role": "user", "content": "go"},
                {"role": "assistant", "content": "calling", "reasoning_content": "think", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"A","days":2}'}},
                    {"id": "c2", "type": "function", "function": {"name": "lookup", "arguments": '{"query":"x"}'}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
                {"role": "tool", "tool_call_id": "c2", "content": "found"},
                {"role": "user", "content": "next"}],
            "three_calls_results_out_of_order": [
                {"role": "system", "content": "sys", "tools": tool_defs},
                {"role": "user", "content": "go"},
                {"role": "assistant", "content": "", "reasoning_content": "r", "tool_calls": [
                    {"id": "a", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"A"}'}},
                    {"id": "b", "type": "function", "function": {"name": "lookup", "arguments": '{"query":"q"}'}},
                    {"id": "c", "type": "function", "function": {"name": "ping", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c", "content": "pong"},
                {"role": "tool", "tool_call_id": "a", "content": "sunny"},
                {"role": "tool", "tool_call_id": "b", "content": "found"},
                {"role": "user", "content": "done"}],
            "multi_call_two_rounds": [
                {"role": "system", "content": "sys", "tools": tool_defs},
                {"role": "user", "content": "go"},
                {"role": "assistant", "content": "", "reasoning_content": "r1", "tool_calls": [
                    {"id": "1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"A"}'}},
                    {"id": "2", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"B"}'}}]},
                {"role": "tool", "tool_call_id": "1", "content": "A is sunny"},
                {"role": "tool", "tool_call_id": "2", "content": "B is rainy"},
                {"role": "assistant", "content": "Both checked.", "reasoning_content": "r2", "tool_calls": [
                    {"id": "3", "type": "function", "function": {"name": "lookup", "arguments": '{"query":"umbrella"}'}},
                    {"id": "4", "type": "function", "function": {"name": "ping", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "4", "content": "pong"},
                {"role": "tool", "tool_call_id": "3", "content": "found"},
                {"role": "user", "content": "thanks"}],
        }
        for name, msgs in convs.items():
            for mode in ("thinking", "chat"):
                with self.subTest(conversation=name, mode=mode):
                    want = ref.encode_messages(copy.deepcopy(msgs), thinking_mode=mode, reasoning_effort=75)
                    got = E.encode_messages(copy.deepcopy(msgs), thinking_mode=mode, reasoning_effort=75)
                    self.assertEqual(str(got), str(want))

    def test_serve_shim_conversions_match_reference_for_multi_calls(self):
        if not REFERENCE.exists():
            self.skipTest(f"1214 reference encoding not present at {REFERENCE}")
        # serve_ds41.py patches the server module globally on import, so run it in a child process
        # and leave this test process's server classes alone for the other test modules.
        tool_defs = [{"type": "function", "function": t} for t in TOOLS]
        anthropic_tools = [{"name": t["function"]["name"], "description": t["function"]["description"],
                            "input_schema": t["function"]["parameters"]} for t in tool_defs]
        req = {"tools": tool_defs, "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": "calling", "reasoning_content": "think", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"A","days":2}'}},
                {"id": "c2", "type": "function", "function": {"name": "lookup", "arguments": '{"query":"x"}'}}]},
            {"role": "tool", "tool_call_id": "c2", "content": "found"},
            {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
            {"role": "user", "content": "next"}]}
        areq = {"system": "sys", "tools": anthropic_tools, "messages": [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "think"}, {"type": "text", "text": "calling"},
                {"type": "tool_use", "id": "c1", "name": "get_weather", "input": {"city": "A", "days": 2}},
                {"type": "tool_use", "id": "c2", "name": "lookup", "input": {"query": "x"}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "c2", "content": "found"},
                {"type": "tool_result", "tool_use_id": "c1", "content": "sunny"},
                {"type": "text", "text": "next"}]}]}
        script = r"""
import json, sys
sys.path.insert(0, %(root)r)
sys.path.insert(0, %(tools)r)
sys.path.insert(0, %(v41)r)
sys.path.insert(0, %(serve)r)
import serve_ds41 as D
from serve.frontend import openai_to_messages, anthropic_to_messages
req = json.loads(sys.argv[1]); areq = json.loads(sys.argv[2])
tpl = D.Ds41Template()
messages, tools, kw = openai_to_messages(req)
openai_prompt = tpl.render(messages, tools=tools, **kw)
messages, tools, kw = anthropic_to_messages({"model": "x", "max_tokens": 10, **areq})
anthropic_prompt = tpl.render(messages, tools=tools, **kw)
print(json.dumps({"openai": openai_prompt, "anthropic": anthropic_prompt}))
""" % {"root": str(ROOT), "tools": str(ROOT / "tools"), "v41": str(ROOT / "tools" / "v41"),
       "serve": str(ROOT / "tools" / "v41" / "serve")}
        out = subprocess.run([sys.executable, "-c", script, json.dumps(req), json.dumps(areq)],
                             capture_output=True, text=True, check=True)
        got = json.loads(out.stdout.strip().splitlines()[-1])
        ref_msgs = [
            {"role": "system", "content": "sys", "tools": tool_defs},
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": "calling", "reasoning_content": "think", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"A","days":2}'}},
                {"id": "c2", "type": "function", "function": {"name": "lookup", "arguments": '{"query":"x"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
            {"role": "tool", "tool_call_id": "c2", "content": "found"},
            {"role": "user", "content": "next"}]
        want = str(E.encode_messages(ref_msgs, thinking_mode="thinking", reasoning_effort=75))
        self.assertEqual(got["openai"], want)
        self.assertEqual(got["anthropic"], want)


if __name__ == "__main__":
    unittest.main()
