"""serve/test_hy4.py - Tencent Hy4-flash in the server: its output (reasoning, answer, GLM-form tool calls with the
template's ':opensource' suffix) parsed from any split of the stream, a cut reply, the forced call, and - where the
pack's chat template is at hand - its effort levels and the family detection.

    .venv/bin/python -m unittest serve.test_hy4      (XOLOTL_HY4_TEMPLATE=<the pack's chat_template.jinja>; default:
                                                      the Hy4-flash Uncensored pack on Team CX2, else those are skipped)

The output cases follow Project Maya's serve/test_hy4_frontend.py (alesha-pro/project-maya, branch hy4-flash).
"""
from __future__ import annotations

import json
import os
import random
import unittest
from pathlib import Path

from serve import hy4
from serve.frontend import ChatTemplate

TEMPLATE = Path(os.environ.get("XOLOTL_HY4_TEMPLATE", "/media/mal/Team CX2/Xolotl/hy4-maya-q3k/"
                                                      "Hy4-flash-Uncensored-GGUF/tokenizer/chat_template.jinja"))
S = hy4.S
TOOLS = [{"name": "get_weather", "parameters": {"type": "object", "properties": {
    "city": {"type": "string"}, "days": {"type": "integer"}}}}]
OUT = (f"Let me think about <b>it</b>.</think{S}>Sure.<tool_calls{S}><tool_call{S}>get_weather<arg_key{S}>city"
       f"</arg_key{S}><arg_value{S}>Paris</arg_value{S}><arg_key{S}>days</arg_key{S}><arg_value{S}>3</arg_value{S}>"
       f"</tool_call{S}></tool_calls{S}>")


def parse(pieces, thinking=True, tools=TOOLS, reason="stop"):
    p = hy4.Hy4OutputParser(thinking=thinking, tools=tools, stream_tools=True)
    evs = []
    for x in pieces:
        evs += p.feed(x)
    evs += p.finish(reason)
    text = lambda kind: "".join(e.text for e in evs if e.kind == kind)   # noqa: E731
    return text("reasoning").strip(), text("content").strip(), [(e.call.name, e.call.arguments) for e in evs
                                                                if e.kind == "tool_call"]


class Hy4Output(unittest.TestCase):
    def test_whole_and_every_split(self):
        want = ("Let me think about <b>it</b>.", "Sure.", [("get_weather", {"city": "Paris", "days": 3})])
        self.assertEqual(parse([OUT]), want)
        rng = random.Random(7)
        for _ in range(200):
            cuts = sorted(rng.sample(range(1, len(OUT)), 12))
            self.assertEqual(parse([OUT[a:b] for a, b in zip([0] + cuts, cuts + [len(OUT)])]), want)

    def test_plain_answer_and_thinking_off(self):
        self.assertEqual(parse([f"hmm</think{S}>", "\n\nHello <there>."]), ("hmm", "Hello <there>.", []))
        self.assertEqual(parse(["Just text, no tags."], thinking=False), ("", "Just text, no tags.", []))

    def test_two_calls_a_multiline_value_and_no_block(self):
        code = "import os\nprint(1 < 2)\n"
        out = (f"plan</think{S}><tool_calls{S}><tool_call{S}>run_python<arg_key{S}>code</arg_key{S}><arg_value{S}>{code}"
               f"</arg_value{S}></tool_call{S}>\n<tool_call{S}>get_weather<arg_key{S}>city</arg_key{S}><arg_value{S}>Oslo"
               f"</arg_value{S}></tool_call{S}></tool_calls{S}>")
        tools = TOOLS + [{"name": "run_python", "parameters": {"type": "object", "properties": {"code": {"type": "string"}}}}]
        r, c, calls = parse([out], tools=tools)
        self.assertEqual((r, c), ("plan", ""))
        self.assertEqual([n for n, _ in calls], ["run_python", "get_weather"])
        self.assertEqual(calls[0][1]["code"].strip(), code.strip())
        # a call without the <tool_calls:S> wrapper is still a call
        self.assertEqual(parse([f"x</think{S}><tool_call{S}>get_weather<arg_key{S}>city</arg_key{S}><arg_value{S}>Rome"
                                f"</arg_value{S}></tool_call{S}>"])[2], [("get_weather", {"city": "Rome"})])

    def test_a_reply_cut_inside_a_tag_sends_no_tag_text(self):
        r, c, calls = parse(["thinking</think", S[:4]], reason="length")
        self.assertEqual((c, calls), ("", []))
        self.assertNotIn("think", r.replace("thinking", ""))

    def test_the_forced_call_opens_in_hy4_spelling(self):
        self.assertEqual(hy4.to_hy4_force("<tool_call>\n<function=get_weather>\n"),
                         f"<tool_calls{S}><tool_call{S}>get_weather")
        self.assertIsNone(hy4.to_hy4_force(None))

    def test_efforts(self):
        tk = hy4.template_kwargs
        self.assertEqual(tk({"enable_thinking": False}), {"reasoning_effort": "no_think"})
        for off in ("none", "no_think", "off", "disabled", "false", "minimal", False):
            with self.subTest(off=off):
                self.assertEqual(tk({"reasoning_effort": off}), {"reasoning_effort": "no_think"})
        self.assertEqual([tk({"reasoning_effort": e})["reasoning_effort"] for e in ("low", "medium", "high", "max", "xhigh")],
                         ["high", "high", "high", "max", "max"])
        self.assertEqual(tk({}), {})

    def test_call_values_preserve_qwen_and_hy4_tags_and_work_after_backtick(self):
        tools = TOOLS + [{"name": "write_file", "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"}}}}]
        qwen_code = 's = "</parameter>\n</function>\n</tool_call>"\nprint(s)'
        hy4_doc = f"Use <think{S}>reasoning</think{S}> and <｜hy_end{S}｜>."
        out = (f"plan</think{S}>See `note\n"
               f"<tool_calls{S}><tool_call{S}>write_file<arg_key{S}>path</arg_key{S}><arg_value{S}>demo.py</arg_value{S}>"
               f"<arg_key{S}>content</arg_key{S}><arg_value{S}>{qwen_code}</arg_value{S}></tool_call{S}>"
               f"<tool_call{S}>write_file<arg_key{S}>path</arg_key{S}><arg_value{S}>hy4.md</arg_value{S}>"
               f"<arg_key{S}>content</arg_key{S}><arg_value{S}>{hy4_doc}</arg_value{S}></tool_call{S}></tool_calls{S}>")
        want_calls = [("write_file", {"path": "demo.py", "content": qwen_code}),
                      ("write_file", {"path": "hy4.md", "content": hy4_doc})]
        for step in (1, 7, len(out)):
            with self.subTest(step=step):
                p = hy4.Hy4OutputParser(thinking=True, tools=tools, stream_tools=True)
                evs = []
                for i in range(0, len(out), step):
                    evs += p.feed(out[i:i + step])
                evs += p.finish("stop")
                r = "".join(e.text for e in evs if e.kind == "reasoning").strip()
                c = "".join(e.text for e in evs if e.kind == "content").strip()
                calls = [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]
                self.assertEqual((r, c, calls), ("plan", "See `note", want_calls))
                for tc in [e.call for e in evs if e.kind == "tool_call"]:
                    streamed = "".join(e.text for e in evs if e.kind == "tool_args" and e.call.id == tc.id)
                    self.assertEqual(json.loads(streamed), tc.arguments)

    def test_cut_unclosed_calls_are_dropped_while_closed_calls_stay(self):
        tools = TOOLS + [{"name": "write_file", "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"}}}}]
        # Cut mid-name, cut mid-first-arg, and cut mid-second-arg on length/cancel must not emit partial calls.
        for reason in ("length", "cancel", "disconnect"):
            for cut in (
                f"plan</think{S}><tool_calls{S}><tool_call{S}>write_fi",
                f"plan</think{S}><tool_calls{S}><tool_call{S}>write_file<arg_key{S}>path</arg_key{S}><arg_value{S}>/tmp/a",
                (f"plan</think{S}><tool_calls{S}><tool_call{S}>write_file<arg_key{S}>path</arg_key{S}><arg_value{S}>a.py"
                 f"</arg_value{S}><arg_key{S}>content</arg_key{S}><arg_value{S}>def f():"),
            ):
                with self.subTest(reason=reason, cut=cut):
                    r, c, calls = parse([cut], tools=tools, reason=reason)
                    self.assertEqual((r, c, calls), ("plan", "", []))
        # A closed call followed by a cut second call keeps only the closed first call.
        mixed = (f"plan</think{S}><tool_calls{S}><tool_call{S}>get_weather<arg_key{S}>city</arg_key{S}>"
                 f"<arg_value{S}>Paris</arg_value{S}></tool_call{S}><tool_call{S}>write_file"
                 f"<arg_key{S}>path</arg_key{S}><arg_value{S}>/tmp/a")
        self.assertEqual(parse([mixed], tools=tools, reason="length"),
                         ("plan", "", [("get_weather", {"city": "Paris"})]))
        # On a natural stop, an omitted </tool_call:S> is recovered only if its arguments closed, not with empty {}.
        omitted_ok = f"plan</think{S}><tool_calls{S}><tool_call{S}>get_weather<arg_key{S}>city</arg_key{S}><arg_value{S}>Rome</arg_value{S}>"
        self.assertEqual(parse([omitted_ok], tools=tools, reason="stop"),
                         ("plan", "", [("get_weather", {"city": "Rome"})]))
        omitted_bad = f"plan</think{S}><tool_calls{S}><tool_call{S}>write_file<arg_key{S}>path</arg_key{S}><arg_value{S}>/tmp/a"
        self.assertEqual(parse([omitted_bad], tools=tools, reason="stop"), ("plan", "", []))

    def test_forced_call_alias_and_non_streaming_parser(self):
        tools = [{"name": "mcp.get_weather", "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}, "days": {"type": "integer"}}}}]
        force = hy4.to_hy4_force("<tool_call>\n<function=get_weather>\n")
        rest = f"<arg_key{S}>city</arg_key{S}><arg_value{S}>Paris</arg_value{S}><arg_key{S}>days</arg_key{S}><arg_value{S}>2</arg_value{S}></tool_call{S}></tool_calls{S}>"
        p = hy4.Hy4OutputParser(thinking=False, tools=tools, stream_tools=False)
        evs = p.feed(force) + p.feed(rest) + p.finish("stop")
        self.assertEqual([e.kind for e in evs], ["tool_call"])
        self.assertEqual((evs[0].call.name, evs[0].call.arguments), ("mcp.get_weather", {"city": "Paris", "days": 2}))
        # Literal '<' held before a Hy4 call is flushed as content ahead of the call.
        p2 = hy4.Hy4OutputParser(thinking=False, tools=TOOLS, stream_tools=True)
        evs2 = p2.feed("a <") + p2.feed(f"<tool_calls{S}><tool_call{S}>get_weather<arg_key{S}>city</arg_key{S}><arg_value{S}>Oslo</arg_value{S}></tool_call{S}></tool_calls{S}>") + p2.finish("stop")
        self.assertEqual("".join(e.text for e in evs2 if e.kind == "content"), "a <")
        self.assertEqual([(e.call.name, e.call.arguments) for e in evs2 if e.kind == "tool_call"],
                         [("get_weather", {"city": "Oslo"})])


@unittest.skipUnless(TEMPLATE.exists(), f"the Hy4 chat template is not at {TEMPLATE}")
class Hy4Template(unittest.TestCase):
    def test_detected_and_deepseek_not(self):
        self.assertTrue(hy4.is_hy4_template(TEMPLATE))
        ds = Path(__file__).resolve().parent / "fixtures" / "deepseek41" / "chat_template.jinja"
        self.assertFalse(hy4.is_hy4_template(ds))

    def test_levels_and_generation_prompt(self):
        t = ChatTemplate(TEMPLATE)
        msgs = [{"role": "user", "content": "Hi"}]
        mode = lambda **kw: hy4.render(t, msgs, None, kw).split("reasoning_effort:")[1].split("<")[0]   # noqa: E731
        self.assertEqual([mode(), mode(reasoning_effort="low"), mode(reasoning_effort="high"),
                          mode(reasoning_effort="max"), mode(enable_thinking=False)],
                         ["high", "high", "high", "max", "no_think"])
        self.assertTrue(hy4.render(t, msgs).endswith(f"<｜hy_middle{S}｜><think{S}>"))
        self.assertTrue(hy4.render(t, msgs, None, {"enable_thinking": False}).endswith(f"<think{S}></think{S}>"))

    def test_a_call_and_its_result_render_in_hy4_form(self):
        t = ChatTemplate(TEMPLATE)
        msgs = [{"role": "user", "content": "weather?"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
                    "name": "get_weather", "arguments": {"city": "Zagreb", "days": 3}}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "sunny"}]
        text = hy4.render(t, msgs, [{"type": "function", "function": TOOLS[0]}])
        self.assertIn(f"<tool_call{S}>get_weather<arg_key{S}>city</arg_key{S}><arg_value{S}>Zagreb</arg_value{S}>", text)
        self.assertIn(f"<tool_response{S}>", text)
        self.assertIn("sunny", text)


@unittest.skipUnless((TEMPLATE.parent / "vocab.json").exists(), "the Hy4 tokenizer is not at hand")
class Hy4SampledIds(unittest.TestCase):
    """The next prompt takes the ids the model sampled (PromptEncoder.extend), not BPE's split of the same text: Hy4
    writes '.' then '\\n\\n' where BPE gives '.\\n\\n' (2026-12-03), and the re-encoded reply left the engine's cache."""

    def setUp(self):
        import json, sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
        import strata_tokenizer as ST
        tp = TEMPLATE.parent
        vocab = json.loads((tp / "vocab.json").read_text(encoding="utf-8"))
        tokens = [None] * len(vocab)
        for t, i in vocab.items():
            tokens[i] = t
        cfg = json.loads((tp / "tokenizer.json").read_text(encoding="utf-8"))
        self.tok = ST.Tokenizer(tokens, (tp / "merges.txt").read_text(encoding="utf-8").split("\n"),
                                json.loads((tp / "token_type.json").read_text()), cfg.get("pre"), cfg.get("special_ids"))
        self.pe = ST.PromptEncoder(self.tok)

    def test_the_sampled_split_is_kept_up_to_the_reply_end(self):
        tok, pe = self.tok, self.pe
        prompt = f"<｜hy_start{S}｜>user<｜hy_middle{S}｜>Hi.<｜hy_end{S}｜><｜hy_start{S}｜>assistant<｜hy_middle{S}｜><think{S}>"
        p_ids = pe.encode(prompt)
        enc = lambda s: tok.encode(s, parse_special=True)   # noqa: E731
        # the model's own split: "Sure" "." "\n\n" (BPE: "Sure" ".\n\n")
        gen = enc("Sure") + enc(".") + enc("\n\n") + enc(f"</think{S}>Done.<｜hy_end{S}｜>")
        reply = tok.decode(gen)
        self.assertNotEqual(enc(reply), gen)              # (the premise: re-encoding gives other ids)
        self.assertTrue(pe.extend(p_ids, gen))
        nxt = prompt + reply + f"<｜hy_start{S}｜>user<｜hy_middle{S}｜>More?<｜hy_end{S}｜>"
        ids = pe.encode(nxt)
        self.assertEqual(ids[:len(p_ids) + len(gen)], p_ids + gen)
        self.assertEqual(tok.decode(ids), nxt)

    def test_a_reply_sent_back_otherwise_keeps_the_prompt_only(self):
        tok, pe = self.tok, self.pe
        prompt = f"<｜hy_start{S}｜>user<｜hy_middle{S}｜>Hi.<｜hy_end{S}｜><｜hy_start{S}｜>assistant<｜hy_middle{S}｜><think{S}>"
        p_ids = pe.encode(prompt)
        gen = tok.encode(f"x.\n\ny</think{S}>Done.<｜hy_end{S}｜>", parse_special=True)
        pe.extend(p_ids, gen)
        nxt = prompt + f"x.\n\nz</think{S}>Done.<｜hy_end{S}｜>"   # the reply edited by the client
        ids = pe.encode(nxt)
        self.assertEqual(ids, tok.encode(nxt, parse_special=True))
        self.assertFalse(pe.extend([1, 2, 3], gen))     # no kept prompt it continues: nothing changes


if __name__ == "__main__":
    unittest.main()
