"""#3441 (a call whose envelope drifted by a token) and #3075 (a call for a tool the request never declared)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import frontend  # noqa: E402

TOOLS = [{"name": "functions.exec", "parameters": {"properties": {"input": {"type": "string"}}}},
         {"name": "shell", "parameters": {"properties": {"cmd": {"type": "string"}}}},
         {"name": "ns.web_search", "parameters": {"properties": {"q": {"type": "string"}}}}]


def body(opener, param="input", value="1+1", name=None):
    return f"<tool_call>\n{opener}\n<parameter={param}>\n{value}\n</parameter>\n</function>\n</tool_call>"


def run(text, width=0, **kw):
    """-> (events, parser); `width` 0 feeds the text whole, else that many characters at a time."""
    p = frontend.OutputParser(thinking=False, stream_tools=True, **kw)
    evs = []
    if width:
        for k in range(0, len(text), width):
            evs += p.feed(text[k:k + width])
    else:
        evs += p.feed(text)
    evs += p.finish()
    return evs, p


def calls(evs):
    return [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]


def text(evs):
    return "".join(e.text or "" for e in evs if e.kind == "content")


class DriftedEnvelope(unittest.TestCase):
    def test_a_dropped_function_keyword_is_still_the_call(self):
        for opener in ("<=functions.exec>", "<function:functions.exec>", "<function =functions.exec>",
                       "<functions.exec>", "<= functions.exec >"):
            for width in (0, 1, 2, 3, 7):
                with self.subTest(opener=opener, width=width):
                    evs, p = run(body(opener), width, tools=TOOLS)
                    self.assertEqual(calls(evs), [("functions.exec", {"input": "1+1"})])
                    self.assertEqual(text(evs), "")
                    self.assertEqual(p.unread, 0)

    def test_a_space_before_the_opener_close_is_still_the_call(self):
        """Seen live (2026-11-13, Qwen3.8-Flash-Next + a RouterOS MCP tool): `<tool_call >` - a space before the
        `>` - went back as text with no call, and the agent stopped there."""
        for spelling in ("<tool_call >", "<toolcall >", "<tool-call >"):
            for recover in (False, True):          # the server runs recover on; it leaked the opener as content
                for width in (0, 1, 2, 3, 7):
                    with self.subTest(spelling=spelling, recover=recover, width=width):
                        raw = body("<function=functions.exec>").replace("<tool_call>", spelling, 1)
                        evs, p = run(raw, width, tools=TOOLS, recover=recover)
                        self.assertEqual(calls(evs), [("functions.exec", {"input": "1+1"})])
                        self.assertEqual(text(evs), "")
                        self.assertEqual(p.unread, 0)

    def test_the_template_form_is_unchanged(self):
        evs, p = run(body("<function=functions.exec>"), 0, tools=TOOLS)
        self.assertEqual(calls(evs), [("functions.exec", {"input": "1+1"})])

    def test_an_undeclared_name_in_a_drifted_opener_stays_text(self):
        for width in (0, 1, 4):
            with self.subTest(width=width):
                raw = body("<=missing>")
                evs, p = run(raw, width, tools=TOOLS)
                self.assertEqual(calls(evs), [])
                self.assertEqual(text(evs), raw)
                self.assertEqual(p.unread, 1)
                self.assertFalse([e for e in evs if e.kind == "tool_start"])

    def test_prose_about_the_tag_is_not_a_drift(self):
        for raw in ("Use a <tool_call> block for that.", "<tool_call> then the name"):
            evs, p = run(raw, 3, tools=TOOLS)
            self.assertEqual(calls(evs), [])
            self.assertEqual(text(evs), raw)
            self.assertEqual(p.unread, 0)

    def test_streamed_and_whole_agree(self):
        raw = "Let me run it.\n" + body("<=shell>", "cmd", "ls") + "\nDone."
        whole, _ = run(raw, 0, tools=TOOLS)
        for width in (1, 2, 5, 11):
            streamed, _ = run(raw, width, tools=TOOLS)
            self.assertEqual(calls(streamed), calls(whole))
            self.assertEqual(text(streamed), text(whole))
        self.assertEqual(calls(whole), [("shell", {"cmd": "ls"})])
        self.assertEqual(text(whole), "Let me run it.Done.")


class OnlyDeclaredTools(unittest.TestCase):
    def test_a_call_for_another_tool_stays_text(self):
        raw = body("<function=get_indicators>", "symbol", "600076")
        for width in (0, 1, 3, 9):
            with self.subTest(width=width):
                evs, p = run("I will check.\n" + raw, width, tools=TOOLS)
                self.assertEqual(calls(evs), [])
                self.assertFalse([e for e in evs if e.kind in ("tool_start", "tool_args")])
                self.assertEqual(text(evs), "I will check.\n" + raw)

    def test_an_unparsed_call_is_counted_and_named_for_the_log(self):
        """T1 rail: a call that went back as text is no longer silent; the server prints its count and the names the model wrote."""
        raw = body("<function=get_indicators>", "symbol", "600076")
        evs, p = run("I will check."+chr(10) + raw, 4, tools=TOOLS)
        self.assertEqual((p.unread, p.unread_names), (1, ["get_indicators"]))
        evs, p = run(body("<function=shell>", "cmd", "ls"), 4, tools=TOOLS)         # a declared call is no unread call
        self.assertEqual((p.unread, p.unread_names), (0, []))

    def test_a_declared_call_after_an_undeclared_one_is_still_a_call(self):
        raw = body("<function=get_indicators>") + "\n" + body("<function=shell>", "cmd", "ls")
        evs, p = run(raw, 5, tools=TOOLS)
        self.assertEqual(calls(evs), [("shell", {"cmd": "ls"})])
        self.assertIn("get_indicators", text(evs))

    def test_the_responses_spelling_of_a_namespace_tool_counts(self):
        evs, p = run(body("<function=ns__web_search>", "q", "x"), 4, tools=TOOLS)
        # PR #3556: the call carries the declared spelling (ns.web_search), the one the client offered, not the model's flat one
        self.assertEqual(calls(evs), [("ns.web_search", {"q": "x"})])

    def test_no_tools_declared(self):
        raw = body("<function=search>", "q", "2+2")
        evs, p = run(raw, 3, tools=None, declared_only=True)
        self.assertEqual((calls(evs), text(evs)), ([], raw))
        evs, p = run(raw, 3, tools=[], declared_only=True)
        self.assertEqual((calls(evs), text(evs)), ([], raw))
        # without the flag (the Responses route: a Codex compaction request keeps its tools in the prompt only)
        evs, p = run(raw, 3, tools=None)
        self.assertEqual(calls(evs), [("search", {"q": "2+2"})])

    def test_the_reasoning_state_is_as_before(self):
        p = frontend.OutputParser(thinking=True, tools=TOOLS, stream_tools=True)
        evs = p.feed("think " + body("<function=shell>", "cmd", "ls") + "</think>\n\nok") + p.finish()
        self.assertEqual(calls(evs), [])


class ForwardUndeclared(unittest.TestCase):
    """The opt-in "forward_undeclared_tool_calls": a call for an undeclared name goes to the client as a call
    (the client answers "No tool named X" and the model recovers) instead of dying as text in the answer."""

    def test_an_undeclared_name_becomes_a_call_when_forwarding(self):
        raw = body("<function=exec_command>", "command", "ls")
        for width in (0, 1, 3, 9):
            with self.subTest(width=width):
                evs, p = run("I will run.\n" + raw, width, tools=TOOLS, forward_undeclared=True)
                self.assertEqual(calls(evs), [("exec_command", {"command": "ls"})])
                self.assertEqual(text(evs), "I will run.")   # the newline before the call is eaten, as for declared calls
                self.assertEqual((p.unread, p.forwarded), (1, 1))
                self.assertEqual(p.unread_names, [])       # not demoted: nothing belongs on the client's rejected list
                self.assertEqual(p.forwarded_names, ["exec_command"])

    def test_off_by_default_stays_text(self):
        raw = body("<function=exec_command>", "command", "ls")
        evs, p = run(raw, 4, tools=TOOLS)
        self.assertEqual((calls(evs), text(evs), p.unread), ([], raw, 1))
        self.assertEqual(p.forwarded, 0)

    def test_no_tools_declared_is_still_text(self):
        raw = body("<function=search>", "q", "2+2")
        evs, p = run(raw, 3, tools=None, declared_only=True, forward_undeclared=True)
        self.assertEqual((calls(evs), text(evs), p.forwarded), ([], raw, 0))
        evs, p = run(raw, 3, tools=[], declared_only=True, forward_undeclared=True)
        self.assertEqual((calls(evs), text(evs), p.forwarded), ([], raw, 0))

    def test_declared_calls_are_untouched_by_the_flag(self):
        raw = "Let me run.\n" + body("<function=shell>", "cmd", "ls") + "\nDone."
        for width in (0, 2, 7):
            with self.subTest(width=width):
                evs, p = run(raw, width, tools=TOOLS, forward_undeclared=True)
                self.assertEqual(calls(evs), [("shell", {"cmd": "ls"})])
                self.assertEqual((p.unread, p.forwarded), (0, 0))

    def test_a_declared_and_a_forwarded_call_side_by_side(self):
        raw = body("<function=get_indicators>", "symbol", "600076") + "\n" + body("<function=shell>", "cmd", "ls")
        evs, p = run(raw, 5, tools=TOOLS, forward_undeclared=True)
        self.assertEqual(calls(evs), [("get_indicators", {"symbol": 600076}), ("shell", {"cmd": "ls"})])
        # no schema for an undeclared name: the value is JSON-decoded by the documented schemaless rule ("600076" -> int)
        self.assertEqual((p.unread, p.forwarded), (1, 1))

    def test_a_forwarded_name_can_be_streamed_and_whole_agree(self):
        raw = body("<function=exec_command>", "command", "ls")
        whole, _ = run(raw, 0, tools=TOOLS, forward_undeclared=True)
        for width in (1, 2, 5, 11):
            streamed, _ = run(raw, width, tools=TOOLS, forward_undeclared=True)
            self.assertEqual(calls(streamed), calls(whole))
            self.assertEqual(text(streamed), text(whole))

    def test_a_whitespace_spelling_of_an_undeclared_name_is_forwarded_too(self):
        # review nit: `<function= exec_command >` died silently AND uncounted before the gate; with the flag it is forwarded
        raw = body("<function= exec_command >", "command", "ls")
        whole, p = run(raw, 0, tools=TOOLS, forward_undeclared=True)
        self.assertEqual(calls(whole), [("exec_command", {"command": "ls"})])
        self.assertEqual((p.unread, p.forwarded, p.forwarded_names), (1, 1, ["exec_command"]))
        for width in (1, 3, 11):
            streamed, _ = run(raw, width, tools=TOOLS, forward_undeclared=True)
            self.assertEqual(calls(streamed), calls(whole))
            self.assertEqual(text(streamed), text(whole))

    def test_a_whitespace_spelling_off_is_unchanged_uncounted_text(self):
        # the off path stays byte-identical to 058f3f51: the drifted spelling is text and nothing counts it
        raw = body("<function= exec_command >", "command", "ls")
        evs, p = run(raw, 4, tools=TOOLS)
        self.assertEqual((calls(evs), text(evs), p.unread, p.forwarded), ([], raw, 0, 0))

    def test_a_whitespace_spelling_of_a_declared_name_is_still_normalized(self):
        raw = body("<function= shell >", "cmd", "ls")
        evs, p = run(raw, 3, tools=TOOLS, forward_undeclared=True)
        self.assertEqual(calls(evs), [("shell", {"cmd": "ls"})])
        self.assertEqual((p.unread, p.forwarded), (0, 0))


if __name__ == "__main__":
    unittest.main()
