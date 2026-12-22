"""The chat routes: OpenAI chat completions, the Responses API and Anthropic messages."""
from __future__ import annotations

import json
import time
import uuid
from contextlib import closing

from serve.api import responses as responses_api
from serve.api.responses import error_body as responses_error_body
from serve.api.anthropic import anthropic_collect, anthropic_events
from serve.engine.errors import EngineDied, EngineError, EngineStarting, EngineStuck, GpuBusy, ModelBusy
from serve.api.grammar import REQUEST_KEY as GRAMMAR_KEY
from serve.api.logit_bias import REQUEST_KEY as BIAS_KEY, checked as checked_bias
from serve.api.logprobs import REQUEST_KEY as LOGPROBS_KEY, checked as checked_logprobs
from serve.config import checked_sampling
from serve.frontend import anthropic_to_messages, forced_call, openai_to_messages
from serve.api.openai import checked_n, checked_return_progress, checked_stream_options, openai_chunks, openai_collect
from serve.api.responses import ResponsesError
from serve.prompt import ContextOverflow, primed
from serve.service import _debug_req
from serve.api.structured import anthropic_format, check_format
from serve.util.text import stop_strings
from serve.handler_body import _checked_max_tokens, _clean_log_token


HOSTED_TOOLS_NOTED_MAX = 64                 # cap tracked unknown hosted-tool names per service


class ChatRoutes:
    """The Handler methods behind /v1/chat/completions, /v1/responses and /v1/messages."""

    def _openai(self, req):
        messages, tools, kw = openai_to_messages(req, self.svc.dialect.late_system)
        tools, force = forced_call(req.get("tool_choice"), tools, self.svc.dialect.forced_opening)   # a bad choice is a 400 before streaming
        check_format(req.get("response_format"))
        kw.update(self.svc.dialect.format_kwargs(req.get("response_format")))
        self.svc.require_grammar(req.get("response_format"))
        checked_sampling(req)                             # a sampling value out of range is a 400 likewise
        checked_n(req)                                   # and an n other than 1: one choice per request
        include_usage = checked_stream_options(req)       # and a stream_options that is not an object
        self.svc.require_more_samplers(req)              # likewise a sampler the server was not started for
        checked_return_progress(req)                      # and a return_progress that is not a boolean
        max_new = _checked_max_tokens(req, "max_completion_tokens", "max_tokens")   # 0/-1: the rest of the context
        req[GRAMMAR_KEY] = self._explicit_grammar(req, self.svc.grammar_for(
            tools, req.get("tool_choice"), req.get("tools"), req.get("response_format"),
            req.get("parallel_tool_calls") is not False), tools)
        self.svc.reasoning_budget(req)                         # a bad value is a 400 before streaming
        stop_strings(req)                                 # likewise a bad stop
        self._open_live("chatcmpl-" + uuid.uuid4().hex[:24], req)
        req[LOGPROBS_KEY] = checked_logprobs(req)         # and a bad logprobs / top_logprobs
        self._take_turn(bool(req.get("stream")), messages=messages)
        self.svc.load()
        req[BIAS_KEY] = checked_bias(req, self.svc.engine)     # a bad logit_bias is a 400 before streaming
        ids, thinking, max_new = self.svc.prepare(messages, tools, kw, max_new, force=force,
                                             image_access=self._image_access())
        _debug_req("openai", req, messages, tools, max_new, thinking, len(ids))
        cancel = self._client_cancel()
        chunks = primed(self.svc.monitor.capture(
            openai_chunks(self.svc, req, ids, thinking, tools, max_new, cancel, force=force,
                          session=self._session_id(req), live=self.live, include_usage=include_usage,
                          pin_session=self._pin_session()), "openai"), ids)
        if not req.get("stream"):
            return self._json(200, openai_collect(chunks))
        self._sse()
        try:
            for c in chunks:
                if c is None:
                    self.wfile.write(b": keep-alive\n\n")      # SSE comment
                else:
                    self.wfile.write(b"data: " + json.dumps(c, ensure_ascii=False).encode() + b"\n\n")
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except OSError:
            cancel.set()                                 # client left: stop the engine
            chunks.close()
        except EngineDied as e:                          # mid-stream
            err = {"error": {"type": "server_error", "message": self._died(e)}}
            self.wfile.write(b"data: " + json.dumps(err, ensure_ascii=False).encode() + b"\n\ndata: [DONE]\n\n")
            self.wfile.flush()
        except ValueError as e:                          # engine ERR after the stream started: no 400 now
            err = {"error": {"type": "server_error", "message": str(e)}}
            self.wfile.write(b"data: " + json.dumps(err, ensure_ascii=False).encode() + b"\n\ndata: [DONE]\n\n")
            self.wfile.flush()

    def _responses(self, req):
        """POST /v1/responses (serve/api/responses.py); after the stream starts, errors are response.failed."""
        try:
            ids, thinking, tools, max_new, asm, req, force = self._responses_prepare(req)
        except ResponsesError as e:
            return self._json(e.status, e.body())
        except ModelBusy as e:
            return self._json(409, responses_error_body(str(e), "server_error", code="model_busy"))
        except (GpuBusy, EngineStarting, EngineStuck, EngineDied) as e:
            return self._json(503, responses_error_body(str(e), "server_error", code="server_error"))
        cancel = self._client_cancel()

        def events():
            yield from asm.start()
            done = None
            with closing(self.svc.run(ids, thinking, tools, max_new, req, cancel, force=force,
                                      session=self._session_id(req), live=self.live,
                                      pin_session=self._pin_session())) as inference:
                for kind, x in inference:
                    if kind == "ping":
                        yield None
                    elif kind == "event":
                        yield from asm.feed(x)
                    elif kind == "logprobs":
                        asm.logprob(*x)
                    elif kind == "done":
                        done = x
            if done is not None and done["finish"] != "cancel" and not cancel.is_set():
                yield from asm.finish(done)

        generation = events()
        try:
            items = primed(self.svc.monitor.capture(generation, "responses"), ids)
        except EngineError:
            raise
        except ValueError as e:                          # too long for the context: found when the engine counted
            err = ResponsesError(str(e), "input", "context_length_exceeded" if "context" in str(e) else None)
            return self._json(err.status, err.body())
        if not req.get("stream"):
            try:
                result = responses_api.collect(items)
            except EngineDied as e:
                return self._json(503, responses_error_body(self._died(e), "server_error",
                                                            code="server_error"))
            except EngineError as e:                     # the engine failed
                return self._json(500, responses_error_body(str(e), "server_error", code="server_error"))
            except ValueError as e:                      # the engine refused the request
                err = ResponsesError(str(e), "input", "context_length_exceeded" if "context" in str(e) else None)
                return self._json(err.status, err.body())
            finally:
                try:
                    items.close()
                finally:
                    generation.close()
            if result is None:
                return
            try:
                return self._json(200, result)
            except ConnectionError:
                if not cancel.is_set():
                    raise
                return
        last = time.monotonic()

        def send(e):
            self.wfile.write(f"event: {e['type']}\n".encode() + b"data: " +
                             json.dumps(e, ensure_ascii=False).encode() + b"\n\n")

        try:
            self._sse()
            for e in items:
                if e is None:
                    # clients' idle timers count events, not SSE comments: send in_progress every 15 s
                    if time.monotonic() - last >= 15:
                        send(asm.in_progress())
                        last = time.monotonic()
                    else:
                        self.wfile.write(b": keep-alive\n\n")
                else:
                    send(e)
                    last = time.monotonic()
                self.wfile.flush()
        except OSError:
            cancel.set()                                 # client left: stop the engine
        except EngineDied as e:                          # mid-stream: response.failed
            self._responses_failed(asm, self._died(e), "server_error", send)
        except ValueError as e:                          # engine ERR after the stream started
            self._responses_failed(asm, str(e), "server_error", send)
        finally:
            try:
                items.close()
            finally:
                # A primed replay may never have started if writing the headers failed.
                generation.close()

    def _responses_failed(self, asm, message, code, send):
        e = asm.failed(message, code)
        try:
            send(e)
            self.wfile.flush()
        except OSError:
            pass

    def _responses_prepare(self, req):
        responses_api.check_request(req)
        messages = responses_api.input_messages(req, self.svc.dialect.late_system)
        items = req.get("input")
        if (not getattr(self.svc, "foreign_compaction_noted", False) and isinstance(items, list)
                and any(item.get("type") in responses_api.COMPACTION_ITEMS for item in items)):
            self.svc.foreign_compaction_noted = True
            print("[server] warning: /v1/responses skipped compaction history it cannot decode", flush=True)
        tools, names, skipped = responses_api.request_tools(req)
        tools, choice = responses_api.allowed_tool_choice(req.get("tool_choice"), tools, names)
        try:
            tools, force = forced_call(choice, tools, self.svc.dialect.forced_opening)
        except ValueError as e:
            raise ResponsesError(str(e), "tool_choice") from None
        kw = responses_api.template_kwargs(req)
        try:
            check_format(responses_api.text_format(req))
        except ValueError as e:
            raise ResponsesError(str(e).replace("response_format", "text.format"), "text.format") from None
        kw.update(self.svc.dialect.format_kwargs(responses_api.text_format(req)))
        try:
            self.svc.require_grammar(responses_api.text_format(req))
        except ValueError as e:
            raise ResponsesError(str(e).replace("response_format", "text.format"), "text.format") from None
        try:
            req[GRAMMAR_KEY] = self._explicit_grammar(req, self.svc.grammar_for(
                tools, choice, req.get("tools"), responses_api.text_format(req),
                req.get("parallel_tool_calls") is not False), tools)
        except ValueError as e:
            raise ResponsesError(str(e), "grammar") from None
        noted = self.svc.__dict__.setdefault("hosted_tools_noted", set())   # once per tool (bounded)
        fresh = sorted(set(skipped) - noted)
        if fresh:
            to_log = []
            for name in fresh:
                if name in responses_api.HOSTED_TOOLS:
                    noted.add(name)
                    to_log.append(name)
                elif len(noted) < HOSTED_TOOLS_NOTED_MAX:
                    noted.add(name)
                    to_log.append(_clean_log_token(name))
            if to_log:
                print(f"[server] warning: /v1/responses ignores hosted tools {', '.join(to_log)}", flush=True)
        try:
            self.svc.reasoning_budget(req)                    # a bad value is a 400 before streaming
        except ValueError as e:
            raise ResponsesError(str(e), "reasoning_budget_tokens") from None
        try:
            checked_sampling(req)
            self.svc.require_more_samplers(req)
        except ValueError as e:
            raise ResponsesError(str(e), str(e).split(":")[0]) from None
        req[LOGPROBS_KEY] = responses_api.requested_logprobs(req)
        try:
            stop_strings(req)
        except ValueError as e:
            raise ResponsesError(str(e), "stop") from None
        self._open_live(responses_api.new_id("resp"), req)
        self._take_turn(bool(req.get("stream")), messages=messages)
        self.svc.load()
        try:
            ids, thinking, max_new = self.svc.prepare(messages, tools, kw, req.get("max_output_tokens") or 0, force=force,
                                                 image_access=self._image_access())
        except ResponsesError:
            raise
        except ValueError as e:                          # too long for the context, or an image without vision
            raise ResponsesError(str(e), "input", "context_length_exceeded" if "context" in str(e) else None) \
                from None
        _debug_req("responses", req, messages, tools, max_new, thinking, len(ids))
        include = req.get("include") if isinstance(req.get("include"), list) else []
        asm = responses_api.Assembler(req, self.svc.model, len(ids), names,
                                      "reasoning.encrypted_content" in include, rid=self.live.id)
        return ids, thinking, tools, max_new, asm, req, force

    def _anthropic(self, req):
        messages, tools, kw = anthropic_to_messages(req, self.svc.anthropic_think_unasked, self.svc.dialect.late_system)
        tools, force = forced_call(req.get("tool_choice"), tools, self.svc.dialect.forced_opening)   # "any" / {"type": "tool", "name": N}
        max_new = _checked_max_tokens(req, "max_tokens")           # 0/-1: the rest of the context
        response_format = anthropic_format(req)            # structured outputs
        kw.update(self.svc.dialect.format_kwargs(response_format))
        try:
            self.svc.require_grammar(response_format)
        except ValueError as e:
            raise ValueError(str(e).replace("response_format json_schema and json_object", "output_config.format json_schema")) from None
        req[GRAMMAR_KEY] = self._explicit_grammar(req, self.svc.grammar_for(
            tools, req.get("tool_choice"), req.get("tools"), response_format), tools)
        self.svc.reasoning_budget(req)                         # a bad value is a 400 before streaming
        checked_sampling(req)                             # likewise a sampling value out of range
        self.svc.require_more_samplers(req)              # likewise a sampler the server was not started for
        req[LOGPROBS_KEY] = checked_logprobs(req)         # Xolotl's logprobs, as Chat Completions takes them
        stop_strings(req)                                 # likewise a bad stop
        self._open_live("msg_" + uuid.uuid4().hex[:24], req)
        self._take_turn(bool(req.get("stream")), messages=messages)
        self.svc.load()
        ids, thinking, max_new = self.svc.prepare(messages, tools, kw, max_new, force=force,
                                             image_access=self._image_access())
        _debug_req("anthropic", req, messages, tools, max_new, thinking, len(ids))
        cancel = self._client_cancel()
        events = primed(self.svc.monitor.capture(
            anthropic_events(self.svc, req, ids, thinking, tools, max_new, cancel, force=force,
                              session=self._session_id(req), live=self.live,
                              pin_session=self._pin_session()), "anthropic"), ids)
        if not req.get("stream"):
            return self._json(200, anthropic_collect(events))
        self._sse()
        try:
            for item in events:
                if item is None:
                    self.wfile.write(b": keep-alive\n\n")
                else:
                    name, e = item
                    self.wfile.write(f"event: {name}\n".encode() + b"data: " +
                                     json.dumps(e, ensure_ascii=False).encode() + b"\n\n")
                self.wfile.flush()
        except OSError:
            cancel.set()
            events.close()
        except EngineDied as e:                          # mid-stream: an Anthropic error event
            err = {"type": "error", "error": {"type": "api_error", "message": self._died(e)}}
            self.wfile.write(b"event: error\ndata: " + json.dumps(err, ensure_ascii=False).encode() + b"\n\n")
            self.wfile.flush()
        except ValueError as e:                          # engine ERR after the stream started
            message = e.anthropic_text() if isinstance(e, ContextOverflow) else str(e)
            err = {"type": "error", "error": {"type": "api_error", "message": message}}
            self.wfile.write(b"event: error\ndata: " + json.dumps(err, ensure_ascii=False).encode() + b"\n\n")
            self.wfile.flush()
