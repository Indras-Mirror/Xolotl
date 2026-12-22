"""A call's arguments may quote the call markers: inside a JSON string they are text, not the start of another call.
The parser alone, then the whole reply through the server."""
import json
import unittest

from serve.models.mistral5 import ARGS, CALL, Mistral5Parser
from serve.tests.test_mistral5_calls import TOOLS, Base


def parse(text, chunk):
    p = Mistral5Parser()
    evs = []
    for i in range(0, len(text), chunk):
        evs += p.feed(text[i:i + chunk])
    evs += p.finish()
    return evs


def calls(evs):
    return [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]


def streamed(evs):
    return "".join(e.text for e in evs if e.kind == "tool_args")


QUOTING = 'CALL = "[TOOL_CALLS]"; ARGS = "[ARGS]"; a path "C:\\\\x" and a \\" quote then [TOOL_CALLS]'


class LiteralMarkers(unittest.TestCase):
    def call_text(self, **args):
        return CALL + "send_message" + ARGS + json.dumps(args)

    def test_markers_quoted_in_a_string_stay_in_the_arguments(self):
        text = self.call_text(body=QUOTING, to="x")
        for chunk in (1, 2, 3, 5, 7, 11, 10000):
            evs = parse(text, chunk)
            self.assertEqual(calls(evs), [("send_message", {"body": QUOTING, "to": "x"})], chunk)
            self.assertEqual([e.kind for e in evs if e.kind in ("tool_start", "content")], ["tool_start"], chunk)
            self.assertEqual(json.loads(streamed(evs)), {"body": QUOTING, "to": "x"}, chunk)

    def test_a_marker_split_across_chunks_inside_a_string(self):
        text = CALL + "f" + ARGS + '{"a": "x[TOOL_C'
        p = Mistral5Parser()
        evs = p.feed(text) + p.feed('ALLS]y"}') + p.finish()
        self.assertEqual(calls(evs), [("f", {"a": "x[TOOL_CALLS]y"})])

    def test_an_escaped_quote_does_not_end_the_string(self):
        text = CALL + "f" + ARGS + json.dumps({"a": 'say "[TOOL_CALLS]g[ARGS]{}" now'})
        for chunk in (1, 4, 10000):
            self.assertEqual(calls(parse(text, chunk)), [("f", {"a": 'say "[TOOL_CALLS]g[ARGS]{}" now'})], chunk)

    def test_a_second_call_after_the_first_closed_still_starts(self):
        text = self.call_text(body=QUOTING) + CALL + "g" + ARGS + json.dumps({"k": 1})
        for chunk in (1, 6, 10000):
            self.assertEqual(calls(parse(text, chunk)), [("send_message", {"body": QUOTING}), ("g", {"k": 1})], chunk)

    def test_a_call_cut_off_inside_a_string_ends_as_text(self):
        text = CALL + "f" + ARGS + '{"a": "unfinished [TOOL_CALLS]'
        evs = parse(text, 5)
        self.assertEqual(calls(evs), [])
        self.assertEqual("".join(e.text for e in evs if e.kind == "content"), text)

    def test_a_marker_outside_a_string_still_separates_calls(self):
        text = CALL + "f" + ARGS + '{"a": 1' + CALL + "g" + ARGS + "{}"
        evs = parse(text, 3)
        self.assertEqual(calls(evs), [("g", {})])
        self.assertIn(CALL + "f" + ARGS + '{"a": 1', "".join(e.text for e in evs if e.kind == "content"))

    def test_plain_calls_are_unchanged(self):
        text = "hello " + CALL + "f" + ARGS + '{"a": "b"}'
        evs = parse(text, 2)
        self.assertEqual(calls(evs), [("f", {"a": "b"})])
        self.assertEqual("".join(e.text for e in evs if e.kind == "content"), "hello ")   # as before the change


SERVED = "[THINK]Think.[/THINK]" + CALL + "get_weather" + ARGS + json.dumps({"city": QUOTING})
ASK = [{"role": "user", "content": "weather?"}]


class QuotedMarkersServed(Base):
    def test_a_whole_reply_has_one_call(self):
        self.serve(SERVED)
        choice = self.post({"messages": ASK, "tools": TOOLS})["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        (call,) = choice["message"]["tool_calls"]
        self.assertEqual((call["function"]["name"], json.loads(call["function"]["arguments"])),
                         ("get_weather", {"city": QUOTING}))
        self.assertFalse(choice["message"].get("content"))

    def test_a_streamed_reply_has_one_call(self):
        self.serve(SERVED)
        reasoning, content, calls, finish = self.streamed({"messages": ASK, "tools": TOOLS})
        self.assertEqual((reasoning, content, finish), ("Think.", "", "tool_calls"))
        self.assertEqual([(name, json.loads(arguments)) for name, arguments in calls], [("get_weather", {"city": QUOTING})])


if __name__ == "__main__":
    unittest.main()
