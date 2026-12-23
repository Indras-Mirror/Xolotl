"""Chat Completions tool results must follow call IDs before the template drops them."""
import copy
import http.client
import json
from pathlib import Path
import unittest

from serve import frontend, inkling, responses
from serve.frontend import ChatTemplate, anthropic_to_messages, openai_to_messages
from serve.server import ByteTokenizer, MockEngine, Service, serve


TEMPLATE = ChatTemplate(Path(__file__).with_name("chat_template.jinja"))


def history():
    return [
        {"role": "user", "content": "Read a.txt and b.txt."},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_a", "type": "function", "function": {
                "name": "read_file", "arguments": '{"path":"a.txt"}'}},
            {"id": "call_b", "type": "function", "function": {
                "name": "read_file", "arguments": '{"path":"b.txt"}'}}]},
        {"role": "tool", "tool_call_id": "call_b", "content": "RESULT_FROM_B"},
        {"role": "tool", "tool_call_id": "call_a", "content": "RESULT_FROM_A"},
    ]


def normalized(messages):
    return openai_to_messages({"messages": messages})[0]


def rendered(messages):
    return TEMPLATE.render(normalized(messages), enable_thinking=False)


class ChatToolResults(unittest.TestCase):
    def test_reversed_results_of_the_same_function_follow_call_ids(self):
        raw = history()
        before = copy.deepcopy(raw)
        ordered = raw[:2] + list(reversed(raw[2:]))
        self.assertEqual(rendered(raw), rendered(ordered))
        self.assertLess(rendered(raw).index("RESULT_FROM_A"), rendered(raw).index("RESULT_FROM_B"))
        self.assertEqual(raw, before)
        messages = normalized(raw)
        self.assertEqual([m["content"] for m in messages[2:]], ["RESULT_FROM_A", "RESULT_FROM_B"])
        self.assertTrue(all(set(m) == {"role", "content"} for m in messages[2:]))
        self.assertTrue(all(set(c) == {"function"} for c in messages[1]["tool_calls"]))

    def test_already_ordered_and_legacy_prompts_are_identical(self):
        ordered = history()
        ordered[2:] = reversed(ordered[2:])
        legacy = copy.deepcopy(ordered)
        for call in legacy[1]["tool_calls"]:
            call.pop("id")
        for result in legacy[2:]:
            result.pop("tool_call_id")
        self.assertEqual(normalized(ordered), normalized(legacy))
        self.assertEqual(rendered(ordered), rendered(legacy))

    def test_ambiguous_or_incomplete_ids_preserve_received_order(self):
        for case in ("missing_call", "missing_result", "duplicate_call", "duplicate_result", "unknown",
                     "list_call", "list_result", "empty_call", "empty_result", "partial"):
            raw = history()
            if case == "missing_call":
                raw[1]["tool_calls"][0].pop("id")
            elif case == "missing_result":
                raw[2].pop("tool_call_id")
            elif case == "duplicate_call":
                raw[1]["tool_calls"][1]["id"] = "call_a"
            elif case == "duplicate_result":
                raw[3]["tool_call_id"] = "call_b"
            elif case == "unknown":
                raw[2]["tool_call_id"] = "unknown"
            elif case == "list_call":
                raw[1]["tool_calls"][0]["id"] = []
            elif case == "list_result":
                raw[2]["tool_call_id"] = []
            elif case == "empty_call":
                raw[1]["tool_calls"][0]["id"] = ""
            elif case == "empty_result":
                raw[2]["tool_call_id"] = ""
            else:
                raw.pop()
            with self.subTest(case=case):
                self.assertEqual([m["content"] for m in normalized(raw)[2:]],
                                 [m["content"] for m in raw[2:]])

    def test_each_tool_run_is_scoped_to_its_assistant_turn(self):
        raw = history() + history()
        self.assertEqual([m["content"] for m in normalized(raw) if m["role"] == "tool"],
                         ["RESULT_FROM_A", "RESULT_FROM_B"] * 2)
        raw = history()
        raw.insert(2, {"role": "user", "content": "intervening message"})
        self.assertEqual([m["content"] for m in normalized(raw) if m["role"] == "tool"],
                         ["RESULT_FROM_B", "RESULT_FROM_A"])

    def test_json_encoded_history_and_calls(self):
        raw = history()
        raw[1]["tool_calls"] = json.dumps(raw[1]["tool_calls"])
        self.assertEqual(normalized(json.dumps(raw)), normalized(history()))

    def test_multimodal_result_moves_with_its_call(self):
        raw = history()
        raw[2]["content"] = [{"type": "text", "text": "RESULT_FROM_B"},
                             {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]
        messages = normalized(raw)
        self.assertEqual(messages[2]["content"], "RESULT_FROM_A")
        self.assertEqual(messages[3]["content"], [{"type": "text", "text": "RESULT_FROM_B"},
                                                {"type": "image", "source": "data:image/png;base64,AA=="}])

    def test_http_engine_receives_the_ordered_prompt(self):
        tok = ByteTokenizer()
        engine = MockEngine(tok, "ok", max_context=4096)
        service = Service(engine, tok, TEMPLATE)
        httpd = serve(service, port=0)
        connection = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
        try:
            connection.request("POST", "/v1/chat/completions", json.dumps({
                "messages": history(), "max_tokens": 16, "reasoning_effort": "none"}),
                {"Content-Type": "application/json"})
            response = connection.getresponse()
            body = response.read()
            self.assertEqual(response.status, 200, body)
            prompt = tok.decode(engine.last_prompt)
            self.assertLess(prompt.index("RESULT_FROM_A"), prompt.index("RESULT_FROM_B"))
        finally:
            connection.close()
            httpd.shutdown()
            httpd.server_close()


def anthropic_history():
    return [
        {"role": "user", "content": "Read a.txt and b.txt."},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "toolu_a", "name": "read_file", "input": {"path": "a.txt"}},
            {"type": "tool_use", "id": "toolu_b", "name": "read_file", "input": {"path": "b.txt"}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "toolu_b", "content": "RESULT_FROM_B"},
            {"type": "tool_result", "tool_use_id": "toolu_a", "content": "RESULT_FROM_A"}]},
    ]


def anthropic_normalized(messages):
    return anthropic_to_messages({"messages": messages})[0]


def anthropic_rendered(messages):
    return TEMPLATE.render(anthropic_normalized(messages), enable_thinking=False)


class AnthropicToolResults(unittest.TestCase):
    def test_reversed_results_of_the_same_function_follow_call_ids(self):
        raw = anthropic_history()
        before = copy.deepcopy(raw)
        ordered = copy.deepcopy(raw)
        ordered[2]["content"].reverse()
        self.assertEqual(anthropic_rendered(raw), anthropic_rendered(ordered))
        self.assertLess(anthropic_rendered(raw).index("RESULT_FROM_A"),
                        anthropic_rendered(raw).index("RESULT_FROM_B"))
        self.assertEqual(raw, before)
        messages = anthropic_normalized(raw)
        self.assertEqual([m["content"] for m in messages[2:]], ["RESULT_FROM_A", "RESULT_FROM_B"])
        self.assertTrue(all(set(m) == {"role", "content"} for m in messages[2:]))
        self.assertTrue(all(set(c) == {"function"} for c in messages[1]["tool_calls"]))

    def test_reversed_results_with_trailing_user_text_and_split_user_turns(self):
        raw = anthropic_history()
        raw[2]["content"].append({"type": "text", "text": "Summarize both."})
        messages = anthropic_normalized(raw)
        self.assertEqual([(m["role"], m["content"]) for m in messages[2:]],
                         [("tool", "RESULT_FROM_A"), ("tool", "RESULT_FROM_B"), ("user", "Summarize both.")])
        split = [
            raw[0],
            raw[1],
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_b", "content": "RESULT_FROM_B"}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_a", "content": "RESULT_FROM_A"}]},
        ]
        self.assertEqual([m["content"] for m in anthropic_normalized(split)[2:]],
                         ["RESULT_FROM_A", "RESULT_FROM_B"])

    def test_already_ordered_and_legacy_prompts_are_identical(self):
        ordered = anthropic_history()
        ordered[2]["content"].reverse()
        legacy = copy.deepcopy(ordered)
        for call in legacy[1]["content"]:
            call.pop("id")
        for result in legacy[2]["content"]:
            result.pop("tool_use_id")
        self.assertEqual(anthropic_normalized(ordered), anthropic_normalized(legacy))
        self.assertEqual(anthropic_rendered(ordered), anthropic_rendered(legacy))

    def test_ambiguous_or_incomplete_ids_preserve_received_order(self):
        for case in ("missing_call", "missing_result", "duplicate_call", "duplicate_result", "unknown",
                     "list_call", "list_result", "empty_call", "empty_result", "partial"):
            raw = anthropic_history()
            if case == "missing_call":
                raw[1]["content"][0].pop("id")
            elif case == "missing_result":
                raw[2]["content"][0].pop("tool_use_id")
            elif case == "duplicate_call":
                raw[1]["content"][1]["id"] = "toolu_a"
            elif case == "duplicate_result":
                raw[2]["content"][1]["tool_use_id"] = "toolu_b"
            elif case == "unknown":
                raw[2]["content"][0]["tool_use_id"] = "unknown"
            elif case == "list_call":
                raw[1]["content"][0]["id"] = []
            elif case == "list_result":
                raw[2]["content"][0]["tool_use_id"] = []
            elif case == "empty_call":
                raw[1]["content"][0]["id"] = ""
            elif case == "empty_result":
                raw[2]["content"][0]["tool_use_id"] = ""
            else:
                raw[2]["content"].pop()
            with self.subTest(case=case):
                got = anthropic_normalized(raw)
                self.assertEqual([m["content"] for m in got[2:]],
                                 [b["content"] for b in raw[2]["content"]])
                self.assertTrue(all("_call_id" not in m for m in got))
                self.assertTrue(all("_call_id" not in c for c in got[1]["tool_calls"]))

    def test_each_tool_run_is_scoped_to_its_assistant_turn(self):
        raw = anthropic_history() + anthropic_history()
        self.assertEqual([m["content"] for m in anthropic_normalized(raw) if m["role"] == "tool"],
                         ["RESULT_FROM_A", "RESULT_FROM_B"] * 2)
        raw = anthropic_history()
        raw.insert(2, {"role": "user", "content": "intervening message"})
        self.assertEqual([m["content"] for m in anthropic_normalized(raw) if m["role"] == "tool"],
                         ["RESULT_FROM_B", "RESULT_FROM_A"])

    def test_multimodal_result_moves_with_its_call(self):
        raw = anthropic_history()
        raw[2]["content"][0]["content"] = [
            {"type": "text", "text": "RESULT_FROM_B"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}]
        messages = anthropic_normalized(raw)
        self.assertEqual(messages[2]["content"], "RESULT_FROM_A")
        self.assertEqual(messages[3]["content"], [
            {"type": "text", "text": "RESULT_FROM_B"},
            {"type": "image", "source": "data:image/png;base64,AA=="}])

    def test_http_anthropic_messages_receives_the_ordered_prompt(self):
        tok = ByteTokenizer()
        engine = MockEngine(tok, "ok", max_context=4096)
        service = Service(engine, tok, TEMPLATE)
        httpd = serve(service, port=0)
        connection = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
        try:
            connection.request("POST", "/v1/messages", json.dumps({
                "model": "m", "messages": anthropic_history(), "max_tokens": 16,
                "thinking": {"type": "disabled"}}),
                {"Content-Type": "application/json"})
            response = connection.getresponse()
            body = response.read()
            self.assertEqual(response.status, 200, body)
            prompt = tok.decode(engine.last_prompt)
            self.assertLess(prompt.index("RESULT_FROM_A"), prompt.index("RESULT_FROM_B"))
        finally:
            connection.close()
            httpd.shutdown()
            httpd.server_close()


class InklingToolResults(unittest.TestCase):
    def setUp(self):
        frontend.use_family("inkling2")
        self.addCleanup(frontend.use_family, None)

    def test_names_follow_call_ids_in_each_turn(self):
        first, second = history(), history()
        first[1]["tool_calls"][1]["function"]["name"] = "stat"
        second[1]["tool_calls"][0]["function"]["name"] = "head"
        messages = normalized(first + second)
        self.assertEqual([m.get("name") for m in messages if m["role"] == "tool"],
                         ["read_file", "stat", "head", "read_file"])
        self.assertNotIn("_call_id", json.dumps(messages))
        prompt = inkling.render(messages)
        self.assertIn("<|message_tool|>stat<|content_text|>RESULT_FROM_B", prompt)
        self.assertIn("<|message_tool|>head<|content_text|>RESULT_FROM_A", prompt)

    def test_only_unambiguous_ids_get_a_name(self):
        raw = history()
        raw[1]["tool_calls"][1]["id"] = "call_a"
        self.assertTrue(all("name" not in m for m in normalized(raw)[2:]))
        raw = history()
        raw[2]["tool_call_id"] = []
        bad, good = normalized(raw)[2:]
        self.assertNotIn("name", bad)
        self.assertEqual(good.get("name"), "read_file")

    def test_messages_and_responses_keep_the_rendered_name(self):
        frontend.use_family("inkling2_loop")
        raw = anthropic_history()
        raw[1]["content"][1]["name"] = "stat"
        self.assertEqual([m.get("name") for m in anthropic_normalized(raw)[2:]], ["read_file", "stat"])
        items = [{"type": "function_call", "namespace": "fs", "name": "stat", "call_id": "a", "arguments": "{}"},
                 {"type": "function_call_output", "call_id": "a", "output": "size"}]
        messages = responses.input_messages({"input": items})
        self.assertIn("<|message_tool|>fs.stat<|content_text|>size", inkling.render(messages))
        frontend.use_family(None)
        self.assertNotIn("name", responses.input_messages({"input": items})[-1])


class GlimmerToolResults(unittest.TestCase):
    """Muse Glimmer 1.5's chat template raises on a tool result without a name, so every result gets one."""

    def setUp(self):
        frontend.use_family("muse-glimmer")
        self.addCleanup(frontend.use_family, None)

    def names(self, messages):
        return [m.get("name") for m in messages if m["role"] == "tool"]

    def test_names_follow_call_ids(self):
        raw = history()
        raw[1]["tool_calls"][1]["function"]["name"] = "stat"
        self.assertEqual(self.names(normalized(raw)), ["read_file", "stat"])
        raw = anthropic_history()
        raw[1]["content"][1]["name"] = "stat"
        self.assertEqual(self.names(anthropic_normalized(raw)), ["read_file", "stat"])

    def test_a_result_without_its_call_still_gets_a_name(self):
        raw = history()
        raw[1]["tool_calls"][1]["function"]["name"] = "stat"
        raw[2].pop("tool_call_id")
        raw[3]["tool_call_id"] = "unknown"
        self.assertEqual(self.names(normalized(raw)), ["read_file", "stat"])     # by position
        orphan = [raw[0], raw[2]]
        self.assertEqual(self.names(normalized(orphan)), ["tool"])               # its call was compacted away


if __name__ == "__main__":
    unittest.main()
