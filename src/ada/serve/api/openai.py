"""OpenAI chat completion chunks, and their non-streaming collection.

`stream_options.include_usage` ends a stream with OpenAI's usage-only chunk (empty `choices`); a stream without it
also gets `usage` on its finish chunk, which Xolotl's monitor and page read, where OpenAI sends none at all.
"""
from __future__ import annotations

import json
import time
import uuid

from serve.api.logprobs import REQUEST_KEY as LOGPROBS_KEY, logprobs_part
from serve.frontend import Event
from serve.service import Service


def checked_return_progress(req: dict) -> bool:
    """llama.cpp's `return_progress`: true sends `prompt_progress` with the chunks of the prompt read; ValueError
    (a 400 before streaming) for anything but a boolean."""
    value = req.get("return_progress")
    if value is not None and not isinstance(value, bool):
        raise ValueError(f"return_progress: expected a boolean, not {value!r}")
    return bool(value) and bool(req.get("stream"))


def checked_n(req: dict) -> None:
    """`n`: this server answers one choice per request (the engine generates one sequence), so anything but 1 is a
    400 before streaming rather than a silently shorter reply."""
    n = req.get("n")
    if n is not None and (isinstance(n, bool) or not isinstance(n, int) or n != 1):
        raise ValueError(f"n: only 1 choice per request, not {n!r}")


def checked_stream_options(req: dict) -> bool:
    """`stream_options.include_usage`: True when the stream ends with OpenAI's usage-only chunk. A request that does
    not stream has no stream to end and is answered as if the flag were absent, as OpenAI ignores it without one.
    Other stream_options keys are ignored; ValueError (a 400 before streaming) for a value that is not an object or a
    boolean."""
    options = req.get("stream_options")
    if options is None:
        return False
    if not isinstance(options, dict):
        raise ValueError("stream_options: expected an object")
    usage = options.get("include_usage")
    if usage is None:
        return False
    if not isinstance(usage, bool):
        raise ValueError("stream_options.include_usage: expected a boolean")
    return usage and bool(req.get("stream"))


def finish_reason(finish: str) -> str:
    """`finish` (Service.run's done reason) as an OpenAI `finish_reason`: "length" is the token cap or the context
    room, and a stop, a cancel, an engine error and a client that left all read "stop", the only word OpenAI has."""
    return "length" if finish == "length" else "stop"


def openai_chunks(svc: Service, req: dict, ids, thinking, tools, max_new, cancel, force=None, session=None, live=None,
                  include_usage: bool = False, pin_session: bool = False):
    cid, created = live.id if live else "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
    model = svc.model

    want_lp = req.get(LOGPROBS_KEY) is not None
    # tokens' logprobs not yet sent with a chunk: the answer's (OpenAI's `content`), and Xolotl's own
    # `reasoning_content` and `tool_calls` (per call index), each riding the next chunk
    lps: list[dict] = []
    lps_reasoning: list[dict] = []
    lps_tools: dict[int, list[dict]] = {}

    def chunk(delta, finish=None):
        choice = {"index": 0, "delta": delta, "finish_reason": finish}
        if want_lp and (lps or lps_reasoning or lps_tools or delta.get("content") or finish):
            choice["logprobs"] = logprobs_part(lps, lps_reasoning, lps_tools)
            lps.clear()
            lps_reasoning.clear()
            lps_tools.clear()
        return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [choice]}

    progress = checked_return_progress(req)
    sent = None                                    # the last prompt_progress sent

    def progress_chunk(final=False):
        """llama.cpp's way: a chunk with an empty assistant delta that carries `prompt_progress`; None when it says
        nothing new.  `final`: the read is over, so processed is the whole prompt."""
        nonlocal sent
        p = svc.prompt_progress(None if ids is None else len(ids))
        if p is None or (final and p["processed"] == p["total"] and sent == p):
            return None
        if final:
            p = {**p, "processed": p["total"]}
        if p == sent:
            return None
        sent = p
        c = chunk({"role": "assistant", "content": None})
        c["prompt_progress"] = p
        return c

    yield chunk({"role": "assistant", "content": ""})
    reading = progress                             # the prompt is still being read
    calls = 0
    streamed = {}                                  # tool call id -> index, for calls sent piece by piece
    finished = set()                               # ... and the ones whose final tool_call came
    for kind, x in svc.run(ids, thinking, tools, max_new, req, cancel, force=force, session=session, live=live,
                           pin_session=pin_session,
                           stream_tools=bool(req.get("stream"))):
        if reading and kind != "ping":
            reading = False                        # the first answer: the read is over
            c = progress_chunk(final=True)
            if c is not None:
                yield c
        if kind == "ping":
            c = progress_chunk() if reading else None
            if c is not None:
                yield c
            yield None
        elif kind == "logprobs":
            channel, entry, index = x
            if channel == "content":
                lps.append(entry)
            elif channel == "reasoning":
                lps_reasoning.append(entry)
            else:
                lps_tools.setdefault(index, []).append(entry)
        elif kind == "event":
            ev: Event = x
            if ev.kind == "reasoning" and ev.text:
                yield chunk({"reasoning_content": ev.text})
            elif ev.kind == "content" and ev.text:
                yield chunk({"content": ev.text})
            elif ev.kind == "tool_start":
                streamed[ev.call.id] = calls
                calls += 1
                yield chunk({"tool_calls": [{"index": streamed[ev.call.id], "id": ev.call.id, "type": "function",
                                             "function": {"name": ev.call.name, "arguments": ""}}]})
            elif ev.kind == "tool_args":
                yield chunk({"tool_calls": [{"index": streamed[ev.call.id], "function": {"arguments": ev.text}}]})
            elif ev.kind == "tool_call" and ev.call.id in streamed:
                finished.add(ev.call.id)
            elif ev.kind == "tool_call":
                yield chunk({"tool_calls": [{"index": calls, "id": ev.call.id, "type": "function",
                                             "function": {"name": ev.call.name,
                                                          "arguments": json.dumps(ev.call.arguments, ensure_ascii=False)}}]})
                calls += 1
        else:
            # a call whose final tool_call never came was cut off: not "tool_calls"
            if lps or lps_reasoning or lps_tools:  # tokens whose text a stop string or the end held back
                yield chunk({})
            whole = calls and streamed.keys() <= finished
            finish = "tool_calls" if whole and x["finish"] == "stop" else finish_reason(x["finish"])
            usage = {"prompt_tokens": len(ids), "completion_tokens": x["completion_tokens"],
                     "total_tokens": len(ids) + x["completion_tokens"],
                     # prompt tokens served from the conversation cache
                     "prompt_tokens_details": {"cached_tokens": min(x.get("reused") or 0, len(ids))},
                     # the completion tokens spent thinking, as /v1/responses reports them
                     "completion_tokens_details": {"reasoning_tokens": x.get("reasoning_tokens", 0)}}
            last = chunk({}, finish)
            last["usage"] = None if include_usage else usage
            if x.get("timings"):
                last["timings"] = x["timings"]          # llama.cpp's field: the speed its clients show
            yield last
            if include_usage:                          # OpenAI's shape: the counts in a chunk of their own
                yield {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                       "choices": [], "usage": usage}


def _is_json(text: str) -> bool:
    try:
        json.loads(text)
        return True
    except ValueError:
        return False


def openai_collect(chunks) -> dict:
    content: list[str] = []
    reasoning: list[str] = []
    append_content = content.append
    append_reasoning = reasoning.append
    by_index: dict = {}
    last = None
    lps = None                                     # the tokens' logprobs, when the request asked
    lps_reasoning: list[dict] = []
    lps_tools: dict[int, list[dict]] = {}
    for c in chunks:
        if c is None:                              # a heartbeat
            continue
        ch = c["choices"][0]
        if "logprobs" in ch:
            part = ch["logprobs"]
            if lps is None:
                lps = []
            lps.extend(part["content"])
            rc = part.get("reasoning_content")
            if rc:
                lps_reasoning.extend(rc)
            tc_lps = part.get("tool_calls")
            if tc_lps:
                for t in tc_lps:
                    lps_tools.setdefault(t["index"], []).extend(t["content"])
        d = ch["delta"]
        text = d.get("content")
        if text:
            append_content(text)
        rtext = d.get("reasoning_content")
        if rtext:
            append_reasoning(rtext)
        tcs = d.get("tool_calls")
        if tcs:                                    # streamed calls arrive in pieces: merge them by index
            for tc in tcs:
                idx = tc.get("index", len(by_index))
                entry = by_index.get(idx)
                if entry is None:
                    entry = [None, [], []]
                    by_index[idx] = entry
                tc_id = tc.get("id")
                if tc_id:
                    entry[0] = tc_id
                fn = tc.get("function")
                if fn:
                    name = fn.get("name")
                    if name:
                        entry[1].append(name)
                    args = fn.get("arguments")
                    if args:
                        entry[2].append(args)
        last = c
    calls = []
    if by_index:
        for i in sorted(by_index):
            cid, names, args = by_index[i]
            calls.append({"id": cid, "type": "function",
                          "function": {"name": "".join(names), "arguments": "".join(args)}})
    finish = last["choices"][0].get("finish_reason") if last is not None else "stop"
    if finish != "tool_calls" and calls:
        calls = [c for c in calls if _is_json(c["function"]["arguments"])]   # a call the output ended inside
    msg = {"role": "assistant", "content": "".join(content) or None}
    reasoning_text = "".join(reasoning)
    if reasoning_text:
        msg["reasoning_content"] = reasoning_text
    if calls:
        msg["tool_calls"] = calls
    if last is None:
        return {"id": "", "object": "chat.completion", "created": 0, "model": "",
                "choices": [{"index": 0, "message": msg, "finish_reason": "stop",
                             **({"logprobs": logprobs_part(lps, lps_reasoning, lps_tools)} if lps is not None else {})}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}
    usage = last["usage"] if "usage" in last else {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    out = {"id": last["id"], "object": "chat.completion", "created": last["created"], "model": last["model"],
           "choices": [{"index": 0, "message": msg, "finish_reason": finish or "stop",
                        **({"logprobs": logprobs_part(lps, lps_reasoning, lps_tools)} if lps is not None else {})}],
           "usage": usage}
    if last.get("timings"):
        out["timings"] = last["timings"]
    return out
