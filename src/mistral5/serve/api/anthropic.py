"""Anthropic messages events and their non-streaming collection."""
from __future__ import annotations

import json
import uuid

from serve.api.logprobs import REQUEST_KEY as LOGPROBS_KEY, logprobs_part
from serve.frontend import Event
from serve.prompt import tokens_known
from serve.service import Service


_EVENT_BLOCK_KIND = {
    "reasoning": "thinking",
    "content": "text",
    "tool_call": "tool_use",
    "tool_start": "tool_use",
}
_STOP_REASON = {"stop": "end_turn", "length": "max_tokens"}


def anthropic_events(svc: Service, req: dict, ids, thinking, tools, max_new, cancel, force=None, session=None,
                     live=None, pin_session: bool = False):
    mid = live.id if live else "msg_" + uuid.uuid4().hex[:24]

    def start():
        return "message_start", {"type": "message_start", "message": {
            "id": mid, "type": "message", "role": "assistant", "model": svc.model, "content": [],
            "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": len(ids), "output_tokens": 0}}}

    # the start carries the prompt's token count: when the engine tokenizes, it opens once the engine has counted
    started = tokens_known(ids)
    if started:
        yield start()
    index, open_kind, used_tool = -1, None, False
    # Basalt's logprobs (the Messages API has none): each delta carries the entries of its tokens, the thinking's,
    # the text's or its call's; what is left rides message_delta
    want_lp = req.get(LOGPROBS_KEY) is not None
    lps: dict = {"content": [], "reasoning": [], "tool": {}}
    calls = -1                                     # the tool_use block being written

    def close():
        return ("content_block_stop", {"type": "content_block_stop", "index": index})

    def delta(d, channel):
        e = {"type": "content_block_delta", "index": index, "delta": d}
        if want_lp:
            e["logprobs"] = lps["tool"].pop(calls, []) if channel == "tool" else lps[channel]
            if channel != "tool":
                lps[channel] = []
        return "content_block_delta", e

    streamed, finished = set(), set()              # calls sent piece by piece; those whose final tool_call came
    for kind, x in svc.run(ids, thinking, tools, max_new, req, cancel, force=force, session=session, live=live,
                           pin_session=pin_session,
                           stream_tools=bool(req.get("stream"))):
        if not started and (kind != "ping" or tokens_known(ids)):
            started = True
            yield start()
        if kind == "event":
            ev: Event = x
            ev_kind = ev.kind
            if ev_kind == "tool_args":
                d = {"type": "input_json_delta", "partial_json": ev.text}
                if want_lp:
                    yield delta(d, "tool")
                else:
                    yield "content_block_delta", {"type": "content_block_delta", "index": index, "delta": d}
                continue
            if ev_kind == "tool_call" and ev.call.id in streamed:
                finished.add(ev.call.id)
                continue
            want = _EVENT_BLOCK_KIND[ev_kind]
            if want != "tool_use":
                text = ev.text
                if not text:
                    continue
                if open_kind != want:
                    if open_kind is not None:
                        yield close()
                    index += 1
                    open_kind = want
                    if want == "thinking":
                        block = {"type": "thinking", "thinking": "", "signature": ""}
                    else:
                        block = {"type": "text", "text": ""}
                    yield "content_block_start", {"type": "content_block_start", "index": index, "content_block": block}
                if want == "thinking":
                    d = {"type": "thinking_delta", "thinking": text}
                    if want_lp:
                        yield delta(d, "reasoning")
                    else:
                        yield "content_block_delta", {"type": "content_block_delta", "index": index, "delta": d}
                else:
                    d = {"type": "text_delta", "text": text}
                    if want_lp:
                        yield delta(d, "content")
                    else:
                        yield "content_block_delta", {"type": "content_block_delta", "index": index, "delta": d}
                continue
            if ev_kind == "tool_start":
                streamed.add(ev.call.id)
                used_tool = True
            if open_kind is not None:
                yield close()
            index += 1
            open_kind = "tool_use"
            call = ev.call
            block = {"type": "tool_use", "id": call.id if call else "",
                     "name": call.name if call else "", "input": {}}
            calls += 1
            yield "content_block_start", {"type": "content_block_start", "index": index, "content_block": block}
            if ev_kind != "tool_start":            # tool_start's input follows as tool_args pieces
                used_tool = True
                d = {"type": "input_json_delta", "partial_json": json.dumps(call.arguments, ensure_ascii=False)}
                if want_lp:
                    yield delta(d, "tool")
                else:
                    yield "content_block_delta", {"type": "content_block_delta", "index": index, "delta": d}
        elif kind == "ping":
            yield None
        elif kind == "logprobs":
            channel, entry, call = x
            (lps["tool"].setdefault(call, []) if channel == "tool" else lps[channel]).append(entry)
        else:
            if open_kind is not None:
                yield close()
            stop = "stop_sequence" if x.get("stop_sequence") is not None else \
                "tool_use" if used_tool and streamed <= finished and x["finish"] == "stop" else \
                _STOP_REASON.get(x["finish"], "end_turn")   # cancel, error, disconnect
            # input_tokens excludes the cached part, which is cache_read_input_tokens
            reused = min(x.get("reused") or 0, len(ids))
            last = {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": x.get("stop_sequence")},
                    "usage": {"input_tokens": len(ids) - reused, "cache_read_input_tokens": reused,
                              "output_tokens": x["completion_tokens"]}}
            if x.get("timings"):
                last["timings"] = x["timings"]         # llama.cpp's field: the speed its clients show
            if want_lp:                             # entries no delta took (a call's closing markup)
                last["logprobs"] = logprobs_part(lps["content"], lps["reasoning"], lps["tool"])
            yield "message_delta", last
            yield "message_stop", {"type": "message_stop"}


def anthropic_collect(events) -> dict:
    msg, blocks = None, []
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    json_parts: list[str] = []
    has_json = False
    append_text = text_parts.append
    append_thinking = thinking_parts.append
    append_json = json_parts.append
    lps, lps_reasoning, lps_tools, tool_n = None, [], {}, -1   # Basalt's logprobs, when the request asked

    def flush_text_and_thinking():
        if text_parts:
            blocks[-1]["text"] += "".join(text_parts)
            text_parts.clear()
        if thinking_parts:
            blocks[-1]["thinking"] += "".join(thinking_parts)
            thinking_parts.clear()

    for item in events:
        if item is None:                           # a heartbeat
            continue
        name, e = item
        if name == "content_block_delta":
            d = e["delta"]
            dt = d["type"]
            if dt == "text_delta":
                t = d["text"]
                if t:
                    append_text(t)
                if "logprobs" in e:
                    if lps is None:
                        lps = []
                    lps.extend(e["logprobs"])
            elif dt == "thinking_delta":
                t = d["thinking"]
                if t:
                    append_thinking(t)
                if "logprobs" in e:
                    if lps is None:
                        lps = []
                    lps_reasoning.extend(e["logprobs"])
            else:                                  # input_json_delta pieces: parsed when complete
                has_json = True
                pj = d["partial_json"]
                if pj:
                    append_json(pj)
                if "logprobs" in e:
                    if lps is None:
                        lps = []
                    lps_tools.setdefault(tool_n, []).extend(e["logprobs"])
            continue
        if name == "content_block_stop":
            if blocks:
                if text_parts or thinking_parts:
                    flush_text_and_thinking()
                if has_json or "_json" in blocks[-1]:
                    raw = "".join(json_parts) if has_json else blocks[-1].pop("_json")
                    if has_json:
                        json_parts.clear()
                        has_json = False
                    try:
                        blocks[-1]["input"] = json.loads(raw or "{}")
                    except ValueError:             # a call the output ended inside: it has no input to give
                        blocks.pop()
        elif name == "content_block_start":
            if blocks:
                if text_parts or thinking_parts:
                    flush_text_and_thinking()
                if has_json:
                    blocks[-1]["_json"] = "".join(json_parts)
                    json_parts.clear()
                    has_json = False
            block = dict(e["content_block"])
            if block["type"] == "tool_use":
                tool_n += 1
            if "_json" in block:
                has_json = True
                pj = block.pop("_json")
                if pj:
                    append_json(pj)
            blocks.append(block)
        elif name == "message_start":
            msg = e["message"]
        elif name == "message_delta":
            if "logprobs" in e:
                if lps is None:
                    lps = []
                part = e["logprobs"]
                lps.extend(part["content"])
                rc = part.get("reasoning_content")
                if rc:
                    lps_reasoning.extend(rc)
                tc_lps = part.get("tool_calls")
                if tc_lps:
                    for t in tc_lps:
                        lps_tools.setdefault(t["index"], []).extend(t["content"])
            if msg is None:
                msg = {"id": "", "type": "message", "role": "assistant", "model": "", "content": [],
                       "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 0, "output_tokens": 0}}
            msg["stop_reason"] = e["delta"]["stop_reason"]
            msg["stop_sequence"] = e["delta"].get("stop_sequence")
            msg["usage"].update(e["usage"])
            if e.get("timings"):
                msg["timings"] = e["timings"]
    if blocks:
        if text_parts or thinking_parts:
            flush_text_and_thinking()
        if has_json or "_json" in blocks[-1]:
            blocks.pop()
    if msg is None:
        msg = {"id": "", "type": "message", "role": "assistant", "model": "", "content": [],
               "stop_reason": "end_turn", "stop_sequence": None, "usage": {"input_tokens": 0, "output_tokens": 0}}
    elif msg.get("stop_reason") is None:
        msg["stop_reason"] = "end_turn"
    msg["content"] = blocks
    if lps is not None:
        msg["logprobs"] = logprobs_part(lps, lps_reasoning, lps_tools)
    return msg
