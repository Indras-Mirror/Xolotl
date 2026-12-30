"""Mistral 5 replies through the OpenAI-compatible server against a scripted engine (no GPU, no pack): the reasoning in
`reasoning_content`, the answer in `content`, one or several `[TOOL_CALLS]name[ARGS]{json}` calls as `tool_calls` whole and
streamed, the tool results of a follow-up turn in the prompt, tool_choice, and the effort mapping."""
import json
import unittest
import urllib.error
import urllib.request

from serve.engine.mock import MockEngine
from serve.handler import serve
from serve.models.mistral5 import EOS, Mistral5, Mistral5Template
from serve.service import Service
from serve.util.text import ByteTokenizer

SPECIALS = ["<s>", EOS, "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]",
            "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[THINK]", "[/THINK]",
            "[TOOL_CALLS]", "[ARGS]", "[IMG]"]


class Tok(ByteTokenizer):
    SPECIALS = SPECIALS


TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "weather",
                                           "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}},
         {"type": "function", "function": {"name": "time", "description": "clock", "parameters": {"type": "object", "properties": {}}}}]
ONE = '[THINK]The user wants the weather.[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'
TWO = ONE + '[TOOL_CALLS]time[ARGS]{}'
ANSWER = "[THINK]Easy.[/THINK]It is 4."


class Base(unittest.TestCase):
    def serve(self, *scripts, **options):
        tok = Tok()
        self.engine = MockEngine(tok, "x", max_context=8192)
        self.engine.scripts = [tok.encode(s + EOS, parse_special=True) for s in scripts]
        self.engine.script = self.engine.scripts[0]
        dialect = Mistral5()
        svc = Service(self.engine, tok, dialect.template(""), model_name="m5", dialect=dialect, **options)
        self.httpd = serve(svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.tok = tok
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def post(self, body, stream=False):
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps({"model": "m5", "max_tokens": 200, **body}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as r:
            raw = r.read().decode()
        return raw if stream else json.loads(raw)

    def prompt(self):
        return self.tok.decode(self.engine.last_prompt)

    def streamed(self, body):
        """-> (reasoning, content, [(name, arguments text)], finish)"""
        reasoning = content = ""
        names, args, finish = {}, {}, None
        for line in self.post({**body, "stream": True}, stream=True).splitlines():
            if not line.startswith("data: {"):
                continue
            c = json.loads(line[6:])["choices"][0]
            d = c["delta"]
            reasoning += d.get("reasoning_content") or ""
            content += d.get("content") or ""
            for tc in d.get("tool_calls") or []:
                names.setdefault(tc["index"], tc["function"].get("name"))
                args[tc["index"]] = args.get(tc["index"], "") + (tc["function"].get("arguments") or "")
            finish = c["finish_reason"] or finish
        return reasoning, content, [(names[i], args[i]) for i in sorted(names)], finish


class Replies(Base):
    MSG = [{"role": "user", "content": "weather in Paris and the time?"}]

    def test_reasoning_and_answer_split(self):
        self.serve(ANSWER)
        m = self.post({"messages": self.MSG})["choices"][0]
        self.assertEqual((m["message"]["reasoning_content"], m["message"]["content"], m["finish_reason"]), ("Easy.", "It is 4.", "stop"))
        self.assertEqual(self.streamed({"messages": self.MSG})[:2], ("Easy.", "It is 4."))

    def test_one_call_whole_and_streamed(self):
        self.serve(ONE)
        c = self.post({"messages": self.MSG, "tools": TOOLS})["choices"][0]
        self.assertEqual(c["finish_reason"], "tool_calls")
        self.assertEqual(c["message"]["reasoning_content"], "The user wants the weather.")
        (call,) = c["message"]["tool_calls"]
        self.assertEqual((call["function"]["name"], json.loads(call["function"]["arguments"])), ("get_weather", {"city": "Paris"}))
        reasoning, content, calls, finish = self.streamed({"messages": self.MSG, "tools": TOOLS})
        self.assertEqual((reasoning, content, finish), ("The user wants the weather.", "", "tool_calls"))
        self.assertEqual([(n, json.loads(a)) for n, a in calls], [("get_weather", {"city": "Paris"})])

    def test_several_calls_whole_and_streamed(self):
        self.serve(TWO)
        calls = self.post({"messages": self.MSG, "tools": TOOLS})["choices"][0]["message"]["tool_calls"]
        self.assertEqual([(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls],
                         [("get_weather", {"city": "Paris"}), ("time", {})])
        self.assertEqual(len({c["id"] for c in calls}), 2)
        streamed = self.streamed({"messages": self.MSG, "tools": TOOLS})[2]
        self.assertEqual([(n, json.loads(a)) for n, a in streamed], [("get_weather", {"city": "Paris"}), ("time", {})])

    def test_no_parallel_calls_without_a_grammar(self):
        self.serve(TWO, grammar=False)
        body = {"messages": self.MSG, "tools": TOOLS, "parallel_tool_calls": False}
        choice = self.post(body)["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertIsNone(choice["message"]["content"])
        calls = choice["message"]["tool_calls"]
        expected = [("get_weather", {"city": "Paris"})]
        self.assertEqual([(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls], expected)
        _, text, streamed, finish = self.streamed(body)
        self.assertEqual((text, finish), ("", "tool_calls"))
        self.assertEqual([(n, json.loads(a)) for n, a in streamed], expected)
        self.assertEqual(len(self.streamed({**body, "parallel_tool_calls": True})[2]), 2)

    def test_no_parallel_calls_skips_an_abandoned_start(self):
        self.serve('[TOOL_CALLS]get_weather[ARGS]{bad}[TOOL_CALLS]time[ARGS]{}', grammar=False)
        body = {"messages": self.MSG, "tools": TOOLS, "parallel_tool_calls": False}
        choice = self.post(body)["choices"][0]
        self.assertEqual([c["function"]["name"] for c in choice["message"]["tool_calls"]], ["time"])
        _, _, calls, finish = self.streamed(body)
        self.assertEqual((calls, finish), ([("time", "{}")], "tool_calls"))

    def test_no_parallel_calls_preserves_truncated_arguments(self):
        reply = '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'
        self.serve(reply, grammar=False)
        cap = len(self.tok.encode(reply.split("Paris")[0], parse_special=True))
        _, _, calls, finish = self.streamed({"messages": self.MSG, "tools": TOOLS, "parallel_tool_calls": False,
                                             "max_tokens": cap})
        self.assertEqual((calls, finish), ([("get_weather", '{"city": "')], "length"))

    def test_a_call_cut_by_the_token_cap_is_dropped(self):
        text = 'Sure.[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'
        self.serve(text)
        whole = len(self.tok.encode(text, parse_special=True))
        for n in range(len("Sure."), whole + 1):
            choice = self.post({"messages": self.MSG, "tools": TOOLS, "max_tokens": n})["choices"][0]
            calls = [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in choice["message"].get("tool_calls") or []]
            self.assertEqual(choice["message"]["content"], "Sure.", n)
            self.assertEqual(calls, [("get_weather", {"city": "Paris"})] if n == whole else [], n)
            self.assertNotIn("[", self.streamed({"messages": self.MSG, "tools": TOOLS, "max_tokens": n})[1], n)

    def test_tool_results_in_a_follow_up_turn(self):
        self.serve(ONE, "[THINK]Done.[/THINK]Sunny in Paris.")
        first = self.post({"messages": self.MSG, "tools": TOOLS})["choices"][0]["message"]
        msgs = self.MSG + [{"role": "assistant", "content": first["content"], "reasoning_content": first["reasoning_content"],
                            "tool_calls": first["tool_calls"]},
                           {"role": "tool", "tool_call_id": first["tool_calls"][0]["id"], "content": "Sunny, 21C"}]
        r = self.post({"messages": msgs, "tools": TOOLS})["choices"][0]["message"]
        self.assertEqual(r["content"], "Sunny in Paris.")
        text = self.prompt()
        self.assertIn('[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}</s>[TOOL_RESULTS]Sunny, 21C[/TOOL_RESULTS]', text)
        self.assertIn("[AVAILABLE_TOOLS]", text)

    def test_several_results_in_one_turn(self):
        self.serve(TWO, "ok")
        first = self.post({"messages": self.MSG, "tools": TOOLS})["choices"][0]["message"]
        msgs = self.MSG + [{"role": "assistant", "content": None, "tool_calls": first["tool_calls"]}] + [
            {"role": "tool", "tool_call_id": c["id"], "content": r} for c, r in zip(first["tool_calls"], ("Sunny", "noon"))]
        self.post({"messages": msgs, "tools": TOOLS})
        self.assertIn("</s>[TOOL_RESULTS]Sunny[/TOOL_RESULTS][TOOL_RESULTS]noon[/TOOL_RESULTS]", self.prompt())

    def test_tool_choice_required_opens_the_call(self):
        for choice, script, ends in (("required", 'get_weather[ARGS]{"city": "Rome"}', "[TOOL_CALLS]"),
                                     ({"type": "function", "function": {"name": "get_weather"}}, '{"city": "Rome"}',
                                      "[TOOL_CALLS]get_weather[ARGS]")):
            with self.subTest(choice=choice):
                self.serve(script)
                c = self.post({"messages": self.MSG, "tools": TOOLS, "tool_choice": choice,
                               "chat_template_kwargs": {"enable_thinking": False}})["choices"][0]
                self.assertEqual(c["finish_reason"], "tool_calls", c)
                self.assertEqual(json.loads(c["message"]["tool_calls"][0]["function"]["arguments"]), {"city": "Rome"})
                self.assertEqual(len(self.engine.requests), 1)
                self.assertFalse(c["message"].get("content"))
                self.assertTrue(self.prompt().endswith(ends), self.prompt()[-60:])

    def test_tool_choice_none_offers_no_tools(self):
        self.serve(ANSWER)
        self.post({"messages": self.MSG, "tools": TOOLS, "tool_choice": "none"})
        self.assertNotIn("[AVAILABLE_TOOLS]", self.prompt())


class Effort(Base):
    def effort(self, **kw):
        self.serve(ANSWER)
        self.post({"messages": [{"role": "user", "content": "x"}], **kw})
        text = self.prompt()
        return json.loads(text.split("[MODEL_SETTINGS]")[1].split("[/MODEL_SETTINGS]")[0])["reasoning_effort"]

    def test_levels(self):
        for given, want in (({}, "high"), ({"reasoning_effort": "low"}, "low"), ({"reasoning_effort": "minimal"}, "low"),
                            ({"reasoning_effort": "medium"}, "high"), ({"reasoning_effort": "high"}, "high"),
                            ({"reasoning_effort": "xhigh"}, "max"), ({"reasoning_effort": "max"}, "max"),
                            ({"reasoning_effort": False}, "low"),
                            ({"chat_template_kwargs": {"enable_thinking": False}}, "low")):
            with self.subTest(given=given):
                self.assertEqual(self.effort(**given), want)

    def test_only_an_unset_effort_falls_back_to_reasoning(self):
        for value, want in ((False, "low"), (None, "max"), ("", "max")):
            with self.subTest(value=value):
                self.assertEqual(self.effort(reasoning_effort=value, reasoning={"effort": "max"}), want)

    def test_a_number_is_refused(self):
        self.serve(ANSWER)
        for value in (0, 5):
            with self.subTest(value=value):
                with self.assertRaises(urllib.error.HTTPError) as e:
                    self.post({"messages": [{"role": "user", "content": "x"}], "reasoning_effort": value})
                self.assertEqual(e.exception.code, 400)


class Format(Base):
    """A JSON response format's schema in the prompt's settings, on each route that renders a request."""
    USER = [{"role": "user", "content": "x"}]
    SCHEMA = {"type": "object", "properties": {"z": {"type": "string"}, "a": {"type": "number"}},
              "required": ["z", "a"], "additionalProperties": False}
    CHAT = {"response_format": {"type": "json_schema", "json_schema": {"name": "w", "schema": SCHEMA}}}
    RESPONSES = {"text": {"format": {"type": "json_schema", "name": "w", "schema": SCHEMA}}}
    ANTHROPIC = {"output_config": {"format": {"type": "json_schema", "schema": SCHEMA}}}
    WANT = {"json_schema": SCHEMA, "reasoning_effort": "high"}

    def to(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps({"model": "m5", **body}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.loads(r.read().decode())

    @staticmethod
    def settings(prompt):
        return json.loads(prompt.split("[MODEL_SETTINGS]")[1].split("[/MODEL_SETTINGS]")[0])

    def test_the_schema_is_in_the_settings_on_each_route(self):
        self.serve('{"z": "x", "a": 1}')
        for path, body in (("/v1/chat/completions", {"messages": self.USER, "max_tokens": 50, **self.CHAT}),
                           ("/v1/responses", {"input": "x", **self.RESPONSES}),
                           ("/v1/messages", {"messages": self.USER, "max_tokens": 50, **self.ANTHROPIC})):
            with self.subTest(path=path):
                self.engine.last_prompt = None
                self.to(path, body)
                self.assertEqual(self.settings(self.prompt()), self.WANT)
        rendered = self.to("/apply-template", {"messages": self.USER, **self.CHAT})["prompt"]
        self.assertEqual(self.settings(rendered), self.WANT)

    def test_the_token_count_is_the_prompt_with_its_schema(self):
        self.serve('{"z": "x", "a": 1}')
        count = self.to("/v1/messages/count_tokens", {"messages": self.USER, **self.ANTHROPIC})["input_tokens"]
        self.assertGreater(count, self.to("/v1/messages/count_tokens", {"messages": self.USER})["input_tokens"])
        self.to("/v1/messages", {"messages": self.USER, "max_tokens": 50, **self.ANTHROPIC})
        self.assertEqual(count, len(self.engine.last_prompt))

    def test_an_invalid_format_is_refused_where_it_is_rendered(self):
        self.serve("x")
        bad = {"type": "json_schema"}                    # no schema: a 400 on the chat route and on /v1/messages
        for path, body in (("/apply-template", {"messages": self.USER, "response_format": bad}),
                           ("/v1/messages/count_tokens", {"messages": self.USER, "output_config": {"format": bad}})):
            with self.subTest(path=path):
                with self.assertRaises(urllib.error.HTTPError) as e:
                    self.to(path, body)
                self.assertEqual(e.exception.code, 400)


class Prompt(unittest.TestCase):
    def test_tools_and_settings_come_before_the_first_user_turn(self):
        out = Mistral5Template().render([{"role": "system", "content": "S"}, {"role": "user", "content": "x"}],
                                        tools=[t["function"] for t in TOOLS])
        self.assertLess(out.index("[AVAILABLE_TOOLS]"), out.index("[MODEL_SETTINGS]"))
        self.assertLess(out.index("[MODEL_SETTINGS]"), out.index("[INST]"))


if __name__ == "__main__":
    unittest.main()
