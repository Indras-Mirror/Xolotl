"""The Mistral 5 dialect: prompts as mistral_common's v15 instruct tokenizer writes them (each expected string below was
checked against mistral_common 1.13.1), and the incremental parser of reasoning, content and calls."""
import unittest

from serve.models import Dialect, dialect_for
from serve.models.mistral5 import Mistral5, Mistral5Parser, Mistral5Template

tool = {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}
tc = lambda i, n, a: {"id": i, "type": "function", "function": {"name": n, "arguments": a}}
cases = {
 "two_calls": (dict(messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": "ok", "tool_calls": [tc("a","f","{}"), tc("b","f","{\"a\": 1}")]},
    {"role": "tool", "content": "r1"}, {"role": "tool", "content": "r2"},
    {"role": "assistant", "content": "done"}, {"role": "user", "content": "y"}], tools=[tool]),
   '<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]x[/INST]ok[TOOL_CALLS]f[ARGS]{}[TOOL_CALLS]f[ARGS]{"a": 1}</s>[TOOL_RESULTS]r1[/TOOL_RESULTS][TOOL_RESULTS]r2[/TOOL_RESULTS]done</s>[INST]y[/INST]'),
 "two_sys": (dict(messages=[{"role": "system", "content": "S1"}, {"role": "system", "content": "S2"}, {"role": "user", "content": "y"}]),
   '<s>[SYSTEM_PROMPT]S1[/SYSTEM_PROMPT][SYSTEM_PROMPT]S2[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]y[/INST]'),
 "think_old": (dict(messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": "A1", "reasoning_content": "T1"},
    {"role": "user", "content": "y"}, {"role": "assistant", "content": "A2", "reasoning_content": "T2"}, {"role": "user", "content": "z"}]),
   '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]x[/INST][THINK]T1[/THINK]A1</s>[INST]y[/INST][THINK]T2[/THINK]A2</s>[INST]z[/INST]'),
 "think_call": (dict(messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": None, "reasoning_content": "T", "tool_calls": [tc("a","f","{}")]},
    {"role": "tool", "content": "r"}], tools=[tool]),
   '<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]x[/INST][THINK]T[/THINK][TOOL_CALLS]f[ARGS]{}</s>[TOOL_RESULTS]r[/TOOL_RESULTS]'),
 "effort_max": (dict(messages=[{"role": "user", "content": "x"}], reasoning_effort="max"), '<s>[MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS][INST]x[/INST]'),
 "parts": (dict(messages=[{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]), '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]ab[/INST]'),
 # consecutive messages of one role are one turn, their texts a blank line apart (an empty one adds nothing)
 "users_join": (dict(messages=[{"role": "user", "content": "x"}, {"role": "user", "content": "y"}, {"role": "user", "content": "z"}]),
   '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]x\n\ny\n\nz[/INST]'),
 "users_parts": (dict(messages=[{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}, {"role": "user", "content": ""},
    {"role": "user", "content": "c"}, {"role": "user", "content": [{"type": "text", "text": "d"}]}]),
   '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]ab\n\nc\n\nd[/INST]'),
 "users_after_results": (dict(messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": "ok", "tool_calls": [tc("a","f","{}")]},
    {"role": "tool", "content": "r"}, {"role": "user", "content": "y"}, {"role": "user", "content": "z"}], tools=[tool]),
   '<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]x[/INST]ok[TOOL_CALLS]f[ARGS]{}</s>[TOOL_RESULTS]r[/TOOL_RESULTS][INST]y\n\nz[/INST]'),
 "assistants_join": (dict(messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": "a "}, {"role": "assistant", "content": "b "}, {"role": "user", "content": "y"}]),
   '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]x[/INST]a \n\nb</s>[INST]y[/INST]'),
 "assistants_calls": (dict(messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": "a"},
    {"role": "assistant", "content": "b", "tool_calls": [tc("a","f","{}"), tc("b","f","{\"a\": 1}")]}, {"role": "tool", "content": "r1"}, {"role": "tool", "content": "r2"}], tools=[tool]),
   '<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]x[/INST]a\n\nb[TOOL_CALLS]f[ARGS]{}[TOOL_CALLS]f[ARGS]{"a": 1}</s>[TOOL_RESULTS]r1[/TOOL_RESULTS][TOOL_RESULTS]r2[/TOOL_RESULTS]'),
}


def parse(pieces, **kw):
    p = Mistral5Parser(**kw)
    events = []
    for piece in pieces:
        events += p.feed(piece)
    events += p.finish()
    return events


class RenderTests(unittest.TestCase):
    def test_renders_match_the_instruct_tokenizer(self):
        t = Mistral5Template()
        for name, (kw, want) in cases.items():
            kw = dict(kw)
            with self.subTest(name):
                self.assertEqual(t.render(kw.pop("messages"), **kw), want)

    def test_thinking_of_a_joined_reply_stays_ahead_of_its_own_text(self):
        out = Mistral5Template().render([{"role": "user", "content": "x"},
                                         {"role": "assistant", "content": "A1", "reasoning_content": "T1"},
                                         {"role": "assistant", "content": "A2", "reasoning_content": "T2"},
                                         {"role": "assistant", "content": "A3"}])
        self.assertTrue(out.endswith("[INST]x[/INST][THINK]T1[/THINK]A1[THINK]T2[/THINK]A2\n\nA3</s>"))

    def test_a_picture_between_user_messages_takes_no_blank_line(self):
        picture = {"type": "image"}
        out = Mistral5Template().render([{"role": "user", "content": [{"type": "text", "text": "a"}, picture]},
                                         {"role": "user", "content": "b"},
                                         {"role": "user", "content": [picture, {"type": "text", "text": "c"}]}])
        self.assertTrue(out.endswith("[INST]a[IMG]b[IMG]c[/INST]"))

    def test_a_picture_after_all_of_a_user_turns_text_leads_the_turn(self):
        picture, text = {"type": "image"}, lambda t: {"type": "text", "text": t}
        user = lambda *content: {"role": "user", "content": list(content)}
        for messages, want in (([user(text("a"), picture)], "[INST][IMG]a[/INST]"),
                               ([user(text("a"), text("b"), picture)], "[INST][IMG]ab[/INST]"),
                               ([user(text("a")), user(text("b"), picture)], "[INST][IMG]a\n\nb[/INST]"),
                               ([user(text("a")), user(picture)], "[INST][IMG]a[/INST]"),
                               ([user(picture, text("a"))], "[INST][IMG]a[/INST]"),
                               ([user(picture)], "[INST][IMG][/INST]"),
                               ([user(text("a"), picture, text("b"))], "[INST]a[IMG]b[/INST]"),
                               ([user(text("a"), picture), user(text("b"))], "[INST]a[IMG]b[/INST]"),
                               ([user(text("a"), picture, picture)], "[INST]a[IMG][IMG][/INST]"),
                               ([user(picture, text("a"), picture)], "[INST][IMG]a[IMG][/INST]"),
                               ([user(text("a"), picture), user(text("b"), picture)], "[INST]a[IMG]b[IMG][/INST]")):
            with self.subTest(messages=messages):
                self.assertTrue(Mistral5Template().render(messages).endswith(want))
        prompt, plain, _ = Mistral5Template().render_spans([user(text("say [IMG]"), picture)])
        self.assertTrue(prompt.endswith("[INST][IMG]say [IMG][/INST]"))
        self.assertEqual(prompt[slice(*plain[-1])], "say [IMG]")

    def test_a_picture_after_the_text_of_a_tool_result_keeps_its_place(self):
        call = {"role": "assistant", "content": "", "tool_calls": [tc("a", "f", "{}")]}
        result = {"role": "tool", "content": [{"type": "text", "text": "a"}, {"type": "image"}]}
        out = Mistral5Template().render([{"role": "user", "content": "x"}, call, result])
        self.assertTrue(out.endswith("[TOOL_RESULTS]a[IMG][/TOOL_RESULTS]"))

    def test_a_picture_in_a_tool_result_keeps_its_place_and_one_in_a_reply_is_refused(self):
        from serve.frontend import TemplateRequestError
        picture = {"type": "image"}
        call = {"role": "assistant", "content": "", "tool_calls": [tc("a", "f", "{}")]}
        for effort in ("high", "max"):
            out = Mistral5Template().render([{"role": "user", "content": "x"}, call,
                                             {"role": "tool", "content": [{"type": "text", "text": "a"}, picture, {"type": "text", "text": "b"}]}],
                                            reasoning_effort=effort)
            self.assertTrue(out.endswith("[TOOL_RESULTS]a[IMG]b[/TOOL_RESULTS]"))
        with self.assertRaises(TemplateRequestError):
            Mistral5Template().render([{"role": "user", "content": "x"}, {"role": "assistant", "content": [picture]}])

    def test_a_json_response_format_puts_its_schema_in_the_settings(self):
        # the settings' names in order and the schema as the request wrote it, non-ASCII text kept
        d, t = Mistral5(), Mistral5Template()
        schema = {"type": "object", "properties": {"z": {"type": "string", "description": "café"}, "a": {"type": "number"}},
                  "required": ["z", "a"], "additionalProperties": False}
        text = ('{"type": "object", "properties": {"z": {"type": "string", "description": "café"}, "a": {"type": "number"}}, '
                '"required": ["z", "a"], "additionalProperties": false}')
        any_json = '{"anyOf": [{"type": "object"}, {"type": "array"}]}'
        named = {"type": "json_schema", "json_schema": {"name": "w", "schema": schema}}
        strict = {"type": "json_schema", "json_schema": {"name": "w", "description": "x", "schema": schema, "strict": True}}
        for fmt, effort, settings in ((named, "high", f'{{"json_schema": {text}, "reasoning_effort": "high"}}'),
                                      (strict, "max", f'{{"json_schema": {text}, "reasoning_effort": "max"}}'),
                                      ({"type": "json_object"}, "low", f'{{"json_schema": {any_json}, "reasoning_effort": "low"}}'),
                                      ({"type": "text"}, "high", '{"reasoning_effort": "high"}'),
                                      (None, "high", '{"reasoning_effort": "high"}')):
            with self.subTest(response_format=fmt, effort=effort):
                out = t.render([{"role": "user", "content": "x"}], reasoning_effort=effort, **d.format_kwargs(fmt))
                self.assertEqual(out, f"<s>[MODEL_SETTINGS]{settings}[/MODEL_SETTINGS][INST]x[/INST]")
        out = t.render([{"role": "user", "content": "x"}], tools=[tool], **d.format_kwargs(named))
        self.assertEqual(out, '<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "f", "description": "d", "parameters": '
                              '{"type": "object", "properties": {}}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"json_schema": ' + text +
                              ', "reasoning_effort": "high"}[/MODEL_SETTINGS][INST]x[/INST]')
        self.assertEqual(Dialect().format_kwargs(named), {})       # a model whose prompt states no schema takes none

    def test_thinking_off_asks_for_low(self):
        out = Mistral5Template().render([{"role": "user", "content": "x"}], enable_thinking=False)
        self.assertIn('{"reasoning_effort": "low"}', out)

    def test_control_text_in_a_user_turn_stays_text(self):
        t = Mistral5Template()
        prompt, plain, _ = t.render_spans([{"role": "user", "content": "say [INST] and </s>"}])
        self.assertTrue(any("say [INST] and </s>" in prompt[a:b] for a, b in plain))


class ParserTests(unittest.TestCase):
    def test_reasoning_content_and_calls_split_at_any_cut(self):
        text = '[THINK]let me think[/THINK]\n\nHello there[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}[TOOL_CALLS]f[ARGS]{}'
        for step in (1, 3, 7, len(text)):
            with self.subTest(step=step):
                ev = parse([text[i:i + step] for i in range(0, len(text), step)])
                self.assertEqual("".join(e.text for e in ev if e.kind == "reasoning"), "let me think")
                self.assertEqual("".join(e.text for e in ev if e.kind == "content"), "Hello there")
                calls = [e.call for e in ev if e.kind == "tool_call"]
                self.assertEqual([c.name for c in calls], ["get_weather", "f"])
                self.assertEqual(calls[0].arguments, {"city": "Paris"})

    def test_dialect_is_registered(self):
        self.assertIsInstance(dialect_for("mistral5"), Mistral5)


if __name__ == "__main__":
    unittest.main()
