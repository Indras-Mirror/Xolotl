"""A reply that comes back in the history keeps the text the engine holds, whatever the client did to its calls."""
import json
import unittest
import urllib.request

from serve import frontend
from serve.engine.mock import MockEngine
from serve.handler import serve
from serve.models import deepseek41_encoding as enc
from serve.models.deepseek41 import DeepSeek41
from serve.service import Service
from serve.tool_calls import ToolCall
from serve.util.text import ByteTokenizer


class DsTok(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + [enc.bos_token, enc.eos_token, enc.USER_SP_TOKEN, enc.ASSISTANT_SP_TOKEN,
                                         enc.SYSTEM_SP_TOKEN]


def param(name, value):
    text, string = (value, "true") if isinstance(value, str) else (json.dumps(value, ensure_ascii=False), "false")
    return f'<｜DSML｜ parameter name="{name}" string="{string}">{text}</｜DSML｜ parameter>\n'


CALL = ('<｜DSML｜ calls>\n<｜DSML｜ invoke name="read">\n' + param("path", "α.txt") + param("offset", 10) +
        param("limit", 5) + param("filter", {"z": 1, "a": [{"y": 2, "b": 3}]}) + "</｜DSML｜ invoke>\n</｜DSML｜ calls>")
ARGS = {"path": "α.txt", "offset": 10, "limit": 5, "filter": {"z": 1, "a": [{"y": 2, "b": 3}]}}
SCHEMA = {"type": "object"}


def by_name(value):
    """What a client that sorts makes of the arguments."""
    return json.loads(json.dumps(value, sort_keys=True))


class RoundTrip(unittest.TestCase):
    def setUp(self):
        self.tok = DsTok()
        d = DeepSeek41()
        self.eng = MockEngine(self.tok, "x", max_context=8192)
        self.httpd = serve(Service(self.eng, self.tok, d.template(""), dialect=d, model_name="ds"), port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def ask(self, path, body, reply=""):
        """(the reply's JSON, the prompt the engine got as text)"""
        self.eng.script = self.tok.encode(reply + enc.eos_token, parse_special=True)
        self.eng.scripts = [self.eng.script]
        req = urllib.request.Request(self.base + path, data=json.dumps({"model": "ds", **body}).encode(),
                                     headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read()), self.tok.decode(self.eng.last_prompt)

    def chat(self, reply, change):
        body = {"max_tokens": 4000, "reasoning_effort": "high", "messages": [{"role": "user", "content": "q"}],
                "tools": [{"type": "function", "function": {"name": "read", "parameters": SCHEMA}}]}
        got, first = self.ask("/v1/chat/completions", body, reply)
        message = got["choices"][0]["message"]
        change(message)
        body["messages"] += [message, {"role": "tool", "tool_call_id": message["tool_calls"][0]["id"], "content": "ok"}]
        return first + reply, self.ask("/v1/chat/completions", body)[1]

    def test_sorted_names_come_back_in_the_models_order(self):
        def sort(message):
            fn = message["tool_calls"][0]["function"]
            fn["arguments"] = json.dumps(by_name(json.loads(fn["arguments"])))
        wrote, prompt = self.chat("hm</think>\n\n" + CALL, sort)
        self.assertTrue(prompt.startswith(wrote))

    def test_a_filled_empty_thinking_is_empty_again(self):
        wrote, prompt = self.chat("</think>\n\n" + CALL, lambda m: m.update(reasoning_content=" "))
        self.assertTrue(prompt.startswith(wrote))
        wrote, prompt = self.chat("\n</think>\n\n" + CALL, lambda m: m.update(reasoning_content=" "))
        self.assertTrue(prompt.startswith(wrote))       # the model's own blank, not the client's

    def test_changed_values_and_thinking_are_kept(self):
        def edit(message):
            fn = message["tool_calls"][0]["function"]
            fn["arguments"] = json.dumps({**by_name(json.loads(fn["arguments"])), "offset": 99})
            message["reasoning_content"] = "other"
        _, prompt = self.chat("hm</think>\n\n" + CALL, edit)
        self.assertIn("<think>other</think>", prompt)
        self.assertIn(param("path", "α.txt") + param("offset", 99) + param("limit", 5), prompt)
        _, prompt = self.chat("hm</think>\n\n" + CALL, lambda m: m.update(reasoning_content=" "))
        self.assertIn("<think> </think>", prompt)       # it had a thinking: what the client sends is its own choice

    def test_messages_and_responses(self):
        reply = "hm</think>\n\n" + CALL
        body = {"max_tokens": 4000, "thinking": {"type": "enabled", "budget_tokens": 3000},
                "messages": [{"role": "user", "content": "q"}], "tools": [{"name": "read", "input_schema": SCHEMA}]}
        got, first = self.ask("/v1/messages", body, reply)
        use = got["content"][-1]
        use["input"] = by_name(use["input"])
        body["messages"] += [{"role": "assistant", "content": got["content"]}, {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": use["id"], "content": "ok"}]}]
        self.assertTrue(self.ask("/v1/messages", body)[1].startswith(first + reply))

        body = {"max_output_tokens": 4000, "reasoning": {"effort": "high"}, "input": [{"role": "user", "content": "q"}],
                "tools": [{"type": "function", "name": "read", "parameters": SCHEMA}]}
        got, first = self.ask("/v1/responses", body, reply)
        call = got["output"][-1]
        call["arguments"] = json.dumps(by_name(json.loads(call["arguments"])))
        body["input"] += got["output"] + [{"type": "function_call_output", "call_id": call["call_id"], "output": "ok"}]
        self.assertTrue(self.ask("/v1/responses", body)[1].startswith(first + reply))


class Memory(unittest.TestCase):
    def history(self, cid, args, **more):
        m = [{"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": args}, "_call_id": cid}], **more}]
        frontend.calls_as_written(m)
        return m[0]

    def test_only_a_known_call_with_the_same_names_changes(self):
        call = ToolCall("f", dict(ARGS))
        frontend.remember_call(call, None)
        names = lambda m: list(m["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(names(self.history(call.id, by_name(ARGS))), list(ARGS))
        self.assertEqual(names(self.history("call_other", by_name(ARGS))), sorted(ARGS))
        self.assertEqual(names(self.history(None, by_name(ARGS))), sorted(ARGS))
        self.assertEqual(names(self.history(call.id, {"path": "x", "limit": 1})), ["path", "limit"])
        self.assertEqual(self.history(call.id, "not an object")["tool_calls"][0]["function"]["arguments"], "not an object")

    def test_the_clients_own_objects_are_not_touched(self):
        call = ToolCall("f", {"b": 1, "a": 2})
        frontend.remember_call(call, None)
        block = {"type": "tool_use", "id": call.id, "name": "f", "input": {"a": 2, "b": 1}}
        messages, _, _ = frontend.anthropic_to_messages({"messages": [{"role": "assistant", "content": [block]}]})
        self.assertEqual(list(messages[0]["tool_calls"][0]["function"]["arguments"]), ["b", "a"])
        self.assertEqual(list(block["input"]), ["a", "b"])

    def test_the_memory_is_bounded_and_keeps_calls_in_use(self):
        first = ToolCall("f", {"b": 1, "a": 2})
        frontend.remember_call(first, None)
        for n in range(frontend._WRITTEN_CALLS_MAX):
            if n % 1000 == 0:
                self.history(first.id, {"a": 2, "b": 1})
            frontend.remember_call(ToolCall("f", {"x": n}), None)
        self.assertLessEqual(len(frontend._WRITTEN_CALLS), frontend._WRITTEN_CALLS_MAX)
        self.assertEqual(list(self.history(first.id, {"a": 2, "b": 1})["tool_calls"][0]["function"]["arguments"]), ["b", "a"])


if __name__ == "__main__":
    unittest.main()
